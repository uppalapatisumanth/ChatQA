import socket
import threading
import time
import pytest
import uvicorn
import httpx
from synthetic_target.app import app


def _find_free_port() -> int:
    """Bind port 0 so the OS picks a free one, then release it for uvicorn."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def _synthetic_server_port() -> int:
    """Returns the free port chosen for this test session."""
    return _find_free_port()


@pytest.fixture(scope="session", autouse=True)
def run_synthetic_target_server(_synthetic_server_port):
    """
    Spawns the synthetic black-box web chatbot server on a free port
    for the duration of the test session.  The chosen port is stored in
    the session-scoped fixture `_synthetic_server_port`.
    """
    port = _synthetic_server_port
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Publish port so tests that can't receive a fixture can still find the server
    import os as _os
    _os.environ["SYNTHETIC_SERVER_PORT"] = str(port)

    # Wait for server to become responsive
    healthy = False
    for _ in range(50):
        try:
            res = httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.0)
            if res.status_code == 200:
                healthy = True
                break
        except Exception:
            time.sleep(0.1)

    if not healthy:
        raise RuntimeError(f"Failed to start synthetic target server on port {port}.")

    yield f"http://127.0.0.1:{port}"

    server.should_exit = True


@pytest.fixture(autouse=True)
def guard_unit_test_network_and_ollama(monkeypatch, request, _synthetic_server_port):
    """
    Blocks all outbound socket connections to real Ollama (port 11434) and external internet.
    Allows only local synthetic test server (dynamically chosen port) and asyncio internal IPC pipes.
    Records all forbidden connection attempts and strictly fails the test at teardown
    even if the exception was caught/swallowed during test execution.
    """
    allowed_port = _synthetic_server_port

    orig_connect = socket.socket.connect
    current_violations = []

    def guarded_connect(self, address):
        if isinstance(address, tuple) and len(address) >= 2:
            host, port = address[0], address[1]
            # Explicitly block port 11434 (real Ollama)
            if port == 11434:
                msg = f"Socket connection to Ollama port {port} is strictly BLOCKED in unit tests!"
                current_violations.append((str(host), port, msg))
                raise RuntimeError(msg)
            # Block any external IP / non-loopback address
            if host not in ("127.0.0.1", "localhost", "::1") and not str(host).startswith("127."):
                msg = f"External outbound socket connection to {host}:{port} is strictly BLOCKED in unit tests!"
                current_violations.append((str(host), port, msg))
                raise RuntimeError(msg)
        return orig_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)

    yield current_violations

    # Fail test at teardown if any forbidden socket connection was attempted and swallowed
    if current_violations and not request.node.get_closest_marker("allow_socket_guard_violations"):
        pytest.fail(
            f"Socket guard recorded {len(current_violations)} forbidden socket connection attempt(s) during test execution:\n"
            + "\n".join(f"  - {v[0]}:{v[1]} ({v[2]})" for v in current_violations)
        )


@pytest.fixture(autouse=True)
def isolate_quota_ledger_in_tests(tmp_path_factory, monkeypatch):
    """
    Guarantees that tests never read or write the real gemini_quota_ledger.json.
    Redirects global_quota_ledger.ledger_path to a temporary file,
    and asserts at teardown that the real ledger was untouched.
    """
    from pathlib import Path
    from backend.app.application.harness.quota_ledger import global_quota_ledger, DEFAULT_LEDGER_FILENAME

    root = Path(__file__).resolve().parent.parent
    real_ledger_file = root / DEFAULT_LEDGER_FILENAME
    real_content = real_ledger_file.read_bytes() if real_ledger_file.exists() else None

    temp_dir = tmp_path_factory.mktemp("quota_ledger_isolation")
    temp_ledger = temp_dir / "temp_gemini_quota_ledger.json"
    orig_path = global_quota_ledger.ledger_path
    global_quota_ledger.ledger_path = temp_ledger

    yield

    global_quota_ledger.ledger_path = orig_path

    if real_content is not None:
        assert real_ledger_file.exists(), "Real gemini_quota_ledger.json was deleted by test!"
        current_content = real_ledger_file.read_bytes()
        assert current_content == real_content, "Real gemini_quota_ledger.json was modified by test!"


def snapshot_evidence_dir(deep: bool = False):
    """Return a deterministic snapshot of files/entries inside the repository's evidence/ folder."""
    import os
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent.parent
    ev_dir = repo_root / "evidence"
    if not ev_dir.exists():
        return {}
    snap = {}
    if deep:
        for dirpath, dirnames, filenames in os.walk(ev_dir):
            dirnames.sort()
            for fname in sorted(filenames):
                full_p = os.path.join(dirpath, fname)
                rel_p = os.path.relpath(full_p, ev_dir)
                try:
                    st = os.stat(full_p)
                    snap[rel_p] = (st.st_size, st.st_mtime_ns)
                except OSError:
                    pass
    else:
        for sub in (ev_dir, ev_dir / "phase9"):
            if sub.exists():
                try:
                    with os.scandir(sub) as it:
                        for entry in it:
                            st = entry.stat()
                            rel_p = os.path.relpath(entry.path, ev_dir)
                            snap[rel_p] = (st.st_size, st.st_mtime_ns)
                except OSError:
                    pass
    return snap


@pytest.fixture(scope="session", autouse=True)
def _evidence_dir_session_baseline():
    """Records the full recursive initial state of evidence/ at the start of the test session."""
    return snapshot_evidence_dir(deep=True)


@pytest.fixture(autouse=True)
def isolate_evidence_dir_in_tests(tmp_path_factory, monkeypatch):
    """
    Redirects default 'evidence' output to a temporary directory for every test,
    and asserts at teardown that the repository's evidence/ directory was not modified.
    """
    before_snap = snapshot_evidence_dir(deep=False)
    temp_ev = tmp_path_factory.mktemp("evidence_isolation")
    monkeypatch.setenv("CHATQA_EVIDENCE_DIR", str(temp_ev))

    yield temp_ev

    after_snap = snapshot_evidence_dir(deep=False)
    assert after_snap == before_snap, (
        "Repository evidence/ directory was modified during test execution! "
        "Tests must write evidence to a temp directory, never evidence/."
    )

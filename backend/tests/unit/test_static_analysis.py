"""
Static Analysis Test — Round 6, Item 9.

Runs ruff (undefined-name / F821 rule) and pyflakes over the backend/app
source tree as part of the test suite, so CI catches NameError-class bugs
(like the missing `import os` that broke all transient tests in round 6)
before they reach production.

The test is kept fast by limiting scope to the application source; test
files themselves are excluded from ruff to avoid false positives on
pytest fixtures.
"""
import subprocess
import sys
from pathlib import Path

import pytest

APP_ROOT = Path(__file__).resolve().parent.parent.parent / "app"
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent


class TestStaticAnalysis:
    """Static analysis checks run as normal pytest tests."""

    def test_ruff_no_undefined_names_in_app(self):
        """
        ruff F821 (undefined-name) must report zero violations in backend/app.
        This catches NameError bugs like `os.environ` without `import os`.
        F401 (unused imports) is excluded — many pre-existing unused imports
        exist and are a separate refactor concern, not a NameError risk.
        """
        result = subprocess.run(
            [
                sys.executable, "-m", "ruff", "check",
                "--select", "F821",        # undefined names only
                "--output-format", "concise",
                str(APP_ROOT),
            ],
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT),
        )
        if result.returncode != 0:
            pytest.fail(
                f"ruff F821 found undefined-name violations in backend/app:\n"
                f"{result.stdout}\n{result.stderr}"
            )

    def test_pyflakes_no_undefined_names_in_app(self):
        """
        pyflakes must report zero undefined-name warnings in backend/app.
        Complements ruff: uses a different parser so each catches what
        the other may miss.
        """
        result = subprocess.run(
            [sys.executable, "-m", "pyflakes", str(APP_ROOT)],
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT),
        )
        # pyflakes exits 1 when it finds issues; filter to only undefined-name
        output = result.stdout + result.stderr
        undef_lines = [
            line for line in output.splitlines()
            if "undefined name" in line.lower() or "undefined" in line.lower()
        ]
        if undef_lines:
            pytest.fail(
                f"pyflakes found undefined-name warnings in backend/app "
                f"({len(undef_lines)} issue(s)):\n"
                + "\n".join(undef_lines)
            )

    def test_ruff_syntax_errors_in_app(self):
        """
        Verify all Python files in backend/app parse and compile without syntax errors.
        Catches broken files before they cause import failures in tests.
        Note: Ruff removed the E999 rule code because syntax errors are always parsed
        natively; compile() provides 100% accurate Python syntax verification.
        """
        syntax_errors = []
        for py_path in APP_ROOT.rglob("*.py"):
            try:
                with open(py_path, "rb") as f:
                    compile(f.read(), str(py_path), "exec")
            except SyntaxError as e:
                syntax_errors.append(f"{py_path}: {e}")
        if syntax_errors:
            pytest.fail(
                f"Syntax errors found in backend/app ({len(syntax_errors)} issue(s)):\n"
                + "\n".join(syntax_errors)
            )

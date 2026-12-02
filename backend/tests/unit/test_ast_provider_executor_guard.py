"""
AST Architectural Guard Tests — ChatQA Phase 9B.

Enforces strict architectural boundaries via static AST analysis:
1. Direct LLM provider generation calls (.generate_text and .generate_structured)
   occur EXCLUSIVELY within ProviderHealthGate, ProviderExecutor, and adapter implementations.
2. Direct SDK (google.genai) and HTTP transport (httpx) imports occur EXCLUSIVELY
   within allowed adapter files.
3. health_check() calls on providers occur EXCLUSIVELY within allowed gating, routing,
   CLI, and harness modules.
"""
import ast
from pathlib import Path
from typing import List, Tuple


def _is_exempt_generation_file(path: Path) -> bool:
    posix_str = path.as_posix()
    # Exempt files for generate_text / generate_structured:
    if posix_str.endswith("backend/app/infrastructure/llm/interface.py"):
        return True
    if "backend/app/infrastructure/llm/adapters/" in posix_str:
        return True
    if posix_str.endswith("backend/app/infrastructure/llm/provider_executor.py"):
        return True
    if posix_str.endswith("backend/app/application/harness/provider_health_gate.py"):
        return True
    return False


def _is_exempt_sdk_httpx_file(path: Path) -> bool:
    posix_str = path.as_posix()
    # Only concrete adapters may import httpx or google.genai
    if "backend/app/infrastructure/llm/adapters/" in posix_str:
        return True
    return False


def _is_exempt_health_check_file(path: Path) -> bool:
    posix_str = path.as_posix()
    # Allowed modules for calling .health_check():
    if "backend/app/infrastructure/llm/adapters/" in posix_str:
        return True
    if posix_str.endswith("backend/app/infrastructure/llm/router.py"):
        return True
    if posix_str.endswith("backend/app/application/harness/provider_health_gate.py"):
        return True
    if posix_str.endswith("backend/app/application/harness/external_harness.py"):
        return True
    if posix_str.endswith("backend/app/interfaces/cli.py"):
        return True
    return False


def test_ast_provider_executor_call_site_guard():
    """
    Scans all Python files in backend/app and asserts that zero non-exempt files
    call .generate_text() or .generate_structured() directly on LLM providers.
    """
    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    app_dir = repo_root / "backend" / "app"

    assert app_dir.exists(), f"App directory {app_dir} not found"

    violations: List[Tuple[str, int, str]] = []

    for py_file in app_dir.rglob("*.py"):
        if _is_exempt_generation_file(py_file):
            continue

        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        except Exception as e:
            violations.append((str(py_file), 0, f"AST parse error: {e}"))
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute):
                    if func.attr in ("generate_text", "generate_structured"):
                        rel_path = py_file.relative_to(repo_root).as_posix()
                        violations.append((rel_path, node.lineno, func.attr))

    if violations:
        msg = "\n".join(
            f"  [VIOLATION] {file}:{line} calls '{attr}' directly bypassing ProviderExecutor/ProviderHealthGate"
            for file, line, attr in violations
        )
        raise AssertionError(
            f"AST Architectural Guard Violation: Found {len(violations)} direct adapter calls outside ProviderExecutor/ProviderHealthGate:\n{msg}"
        )


def test_ast_direct_sdk_and_httpx_imports_guard():
    """
    Scans all Python files in backend/app and asserts that google.genai and httpx
    are NEVER imported outside adapter files.
    """
    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    app_dir = repo_root / "backend" / "app"

    assert app_dir.exists(), f"App directory {app_dir} not found"

    violations: List[Tuple[str, int, str]] = []

    for py_file in app_dir.rglob("*.py"):
        if _is_exempt_sdk_httpx_file(py_file):
            continue

        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        except Exception as e:
            violations.append((str(py_file), 0, f"AST parse error: {e}"))
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in ("httpx", "google.genai") or alias.name.startswith("google.genai"):
                        rel_path = py_file.relative_to(repo_root).as_posix()
                        violations.append((rel_path, node.lineno, f"import {alias.name}"))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "httpx" or mod.startswith("google.genai"):
                    rel_path = py_file.relative_to(repo_root).as_posix()
                    violations.append((rel_path, node.lineno, f"from {mod} import ..."))

    if violations:
        msg = "\n".join(
            f"  [VIOLATION] {file}:{line} imports '{detail}' outside adapter boundary"
            for file, line, detail in violations
        )
        raise AssertionError(
            f"AST Architectural Guard Violation: Found {len(violations)} forbidden SDK/HTTP imports outside adapters:\n{msg}"
        )


def test_ast_health_check_call_site_guard():
    """
    Scans all Python files in backend/app and asserts that .health_check() calls
    occur only within authorized gating, routing, CLI, and harness modules.
    """
    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    app_dir = repo_root / "backend" / "app"

    assert app_dir.exists(), f"App directory {app_dir} not found"

    violations: List[Tuple[str, int, str]] = []

    for py_file in app_dir.rglob("*.py"):
        if _is_exempt_health_check_file(py_file):
            continue

        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        except Exception as e:
            violations.append((str(py_file), 0, f"AST parse error: {e}"))
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute):
                    if func.attr == "health_check":
                        rel_path = py_file.relative_to(repo_root).as_posix()
                        violations.append((rel_path, node.lineno, func.attr))

    if violations:
        msg = "\n".join(
            f"  [VIOLATION] {file}:{line} calls '{attr}' outside authorized router/gate/harness modules"
            for file, line, attr in violations
        )
        raise AssertionError(
            f"AST Architectural Guard Violation: Found {len(violations)} health_check calls outside authorized modules:\n{msg}"
        )

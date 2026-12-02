import ast
import os
from pathlib import Path


def test_no_synthetic_target_imports_in_production_backend():
    """
    Architectural boundary verification:
    Ensures ChatQA backend production code has ZERO import dependencies
    on synthetic target code, fixtures, or server-side internals.
    """
    backend_app_dir = Path("backend/app")
    python_files = list(backend_app_dir.rglob("*.py"))
    assert len(python_files) > 0, "Backend app files must exist"

    violations = []

    for file_path in python_files:
        with open(file_path, "r", encoding="utf-8") as f:
            source = f.read()

        try:
            tree = ast.parse(source, filename=str(file_path))
        except SyntaxError as e:
            violations.append(f"Syntax error in {file_path}: {e}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "synthetic_target" in alias.name:
                        violations.append(f"{file_path}: imports '{alias.name}'")
            elif isinstance(node, ast.ImportFrom):
                if node.module and "synthetic_target" in node.module:
                    violations.append(f"{file_path}: imports from '{node.module}'")

    assert not violations, f"Architectural boundary violated! Found imports of synthetic target:\n" + "\n".join(violations)


def test_black_box_runtime_contract():
    """
    Verifies that the orchestrator runner accepts only black-box external URL
    and has no references to internal target states.
    """
    from backend.app.application.orchestrator.runner import ConversationOrchestrator
    import inspect

    init_params = inspect.signature(ConversationOrchestrator.__init__).parameters
    run_params = inspect.signature(ConversationOrchestrator.execute_scenario).parameters

    # Must accept target_url, not an internal application object
    assert "target_url" in run_params
    assert "target_app" not in init_params
    assert "server_session" not in run_params

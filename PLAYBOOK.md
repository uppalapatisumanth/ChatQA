# Antigravity Playbook — Pre-Report Checklist

Rules Antigravity checks before reporting any round complete:

- **Zero Gemini calls** unless explicitly told it's a live-run turn.
- **Never claim a fix works** without pasting real `pytest` output.
- **Every "done" claim** needs a test name + passing output, not a description.
- **Mutations:** break the real code, show the test fail, restore it, and show `git diff` is clean.
- **Full `backend/tests` suite** must pass before tagging a checkpoint.
- **Quota:** before any live run, print the ledger's remaining count and require explicit `"run live"` confirmation — never infer it.
- **Evidence:** tests must never write into `evidence/` (only temporary directories).
- **No scope creep:** do not add flags or behaviors not explicitly requested.

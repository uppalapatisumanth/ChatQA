"""
make_release_zip.py — Clean Release Archive Builder for ChatQA Pro.

Creates a clean release zip archive while strictly excluding:
- .env and any *.env secret files (except .env.example)
- evidence/ and evidence_debug/ directories
- node_modules/ and .git/ directories
- Caches (__pycache__, .pytest_cache, .ruff_cache, .mypy_cache, *.pyc, *.pyo)
- Scratch scripts, temporary logs, and existing *.zip archives

Prints the output path, file count, and final archive size in bytes and MB.
"""
import os
from pathlib import Path
from typing import Optional
import zipfile


EXCLUDED_DIRS = {
    ".git",
    "evidence",
    "evidence_debug",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".venv",
    "venv",
    "dist",
    "build",
    "chatqa_pro.egg-info",
}

EXCLUDED_FILES = {
    ".env",
    ".pytest_cache.zip",
    "rebuild_all_clean.zip",
    "chatqa_release.zip",
    "build_157_detailed_matrix.py",
    "export_157_html.py",
    "export_reports.py",
    "generate_matrix.py",
    "polish_rows.py",
    "rebuild_all_clean.py",
    "rebuild_clean.py",
    "round11_adapter_review.txt",
    "round11_agent_review.txt",
    "server_err.log",
    "server_out.log",
    "test_status.log",
}

EXCLUDED_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".pyd",
    ".log",
    ".zip",
}


def should_exclude(rel_path: Path) -> bool:
    parts = rel_path.parts
    for part in parts[:-1]:
        if part in EXCLUDED_DIRS or part.endswith(".egg-info"):
            return True

    name = rel_path.name
    if name in EXCLUDED_FILES:
        return True
    if name.startswith(".env") and name != ".env.example":
        return True
    if rel_path.suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    return False


def build_release_zip(
    root_dir: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> Path:
    root = (root_dir or Path(__file__).resolve().parent).resolve()
    out_zip = (output_path or (root / "chatqa_release.zip")).resolve()

    included_files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in EXCLUDED_DIRS and not d.endswith(".egg-info")
        )
        curr_dir = Path(dirpath)
        for fname in sorted(filenames):
            item = curr_dir / fname
            if item.resolve() == out_zip:
                continue
            rel = item.relative_to(root)
            if should_exclude(rel):
                continue
            included_files.append((item, rel.as_posix()))

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item, arcname in included_files:
            zf.write(item, arcname=arcname)

    size_bytes = out_zip.stat().st_size
    size_mb = size_bytes / (1024 * 1024)
    print(
        f"[RELEASE ZIP] Created {out_zip.name}: {len(included_files)} files, "
        f"{size_bytes:,} bytes ({size_mb:.2f} MB)"
    )
    return out_zip


if __name__ == "__main__":
    build_release_zip()

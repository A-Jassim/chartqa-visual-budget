"""Reject generated artifacts and notebook payloads from Git's candidate files."""

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_DIRS = {
    "data",
    "results",
    "outputs",
    ".local_archive",
    ".venv",
    ".auth",
    "__pycache__",
    "wandb",
    ".git",
    ".vscode",
}
FORBIDDEN_SUFFIXES = {
    ".csv",
    ".tsv",
    ".jsonl",
    ".npy",
    ".npz",
    ".parquet",
    ".arrow",
    ".png",
    ".jpg",
    ".svg",
    ".pdf",
    ".zip",
    ".pt",
    ".pth",
    ".safetensors",
    ".pyc",
}


def check(path):
    errors = []
    relative = path.relative_to(ROOT)
    if set(relative.parts) & FORBIDDEN_DIRS or path.suffix in FORBIDDEN_SUFFIXES:
        return [f"Generated/private artifact: {relative}"]
    if path.name.endswith(":Zone.Identifier") or path.name.startswith("client_secret"):
        return [f"Local metadata or credentials: {relative}"]
    if not path.is_file():
        return errors
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".ipynb":
        nb = json.loads(text)
        for index, cell in enumerate(nb["cells"]):
            if (
                cell.get("outputs")
                or cell.get("execution_count") is not None
                or cell.get("attachments")
            ):
                errors.append(f"Notebook output/attachment: {relative}, cell {index}")
            source = "".join(cell.get("source", []))
            if re.search(r"[A-Za-z0-9+/]{1000,}={0,2}", source):
                errors.append(f"Embedded data: {relative}, cell {index}")
    elif path.suffix == ".py":
        ast.parse(text, filename=str(relative))
    if re.search(
        r"(?:hf_[A-Za-z0-9]{25,}|ghp_[A-Za-z0-9]{30,}|gho_[A-Za-z0-9]{30,}|AIza[A-Za-z0-9_-]{30,}|wandb_[A-Za-z0-9_-]{20,})",
        text,
    ):
        errors.append(f"Possible credential: {relative}")
    return errors


def main():
    top = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--show-toplevel"], capture_output=True, text=True
    )
    if top.returncode == 0 and Path(top.stdout.strip()).resolve() == ROOT:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(ROOT),
                "ls-files",
                "--cached",
                "--others",
                "--exclude-standard",
                "-z",
            ],
            check=True,
            capture_output=True,
        )
        paths = sorted({ROOT / p.decode() for p in result.stdout.split(b"\0") if p})
    else:
        paths = sorted(
            p
            for p in ROOT.rglob("*")
            if p.is_file() and not (set(p.relative_to(ROOT).parts) & FORBIDDEN_DIRS)
        )
    errors = [error for path in paths for error in check(path)]
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"Checked {len(paths)} repository files: no generated artifacts or notebook outputs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

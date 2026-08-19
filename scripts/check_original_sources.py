from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "original_app"

EXPECTED_FILES = {
    "api-service/app.py": 500,
    "model-service/app.py": 1500,
    "frontend/src/components/Home.js": 400,
}
GENERATED_DIRECTORIES = {"__pycache__", "build", "node_modules"}

SECRET_PATTERNS = {
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "GitHub token": re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}"),
    "OpenAI key": re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    "Google API key": re.compile(r"AIza[0-9A-Za-z_-]{30,}"),
}


def main() -> None:
    for relative_path, minimum_lines in EXPECTED_FILES.items():
        path = ORIGINAL / relative_path
        if not path.is_file():
            raise SystemExit(f"Missing original source: {relative_path}")
        line_count = len(path.read_text(errors="ignore").splitlines())
        if line_count < minimum_lines:
            raise SystemExit(
                f"Original source looks truncated: {relative_path} has {line_count} lines"
            )

    for relative_path in ("api-service/app.py", "model-service/app.py"):
        path = ORIGINAL / relative_path
        ast.parse(path.read_text(), filename=str(path))

    hits = []
    for path in ORIGINAL.rglob("*"):
        if (
            not path.is_file()
            or GENERATED_DIRECTORIES.intersection(path.parts)
            or path.stat().st_size > 10_000_000
        ):
            continue
        text = path.read_text(errors="ignore")
        for label, pattern in SECRET_PATTERNS.items():
            if pattern.search(text):
                hits.append(f"{path.relative_to(ROOT)}: {label}")
    if hits:
        raise SystemExit("Credential-like content found:\n" + "\n".join(hits))

    print("Original source integrity and credential checks passed.")


if __name__ == "__main__":
    main()

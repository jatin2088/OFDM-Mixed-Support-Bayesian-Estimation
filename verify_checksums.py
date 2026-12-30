"""Verify the study archive's packaged files against its SHA-256 manifest."""

import hashlib
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    manifest = root / "CONTENTS_SHA256.txt"
    lines = manifest.read_text(encoding="utf-8").splitlines()
    mismatches = []
    for line in lines:
        expected, relative_path = line.split("  ", 1)
        file = (root / relative_path).resolve()
        if not file.is_relative_to(root) or not file.is_file():
            mismatches.append(relative_path)
            continue
        with file.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            mismatches.append(relative_path)
    if mismatches:
        raise SystemExit("Checksum failure: " + ", ".join(mismatches))
    print(f"Verified {len(lines)} archived files")


if __name__ == "__main__":
    main()

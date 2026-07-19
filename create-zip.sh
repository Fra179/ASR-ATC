#!/usr/bin/env bash
# Zips the project for cloud training, excluding the (large, local-only)
# dataset directory and local dev/cache artifacts.
#
# Usage: ./create-zip.sh [output.zip]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

OUTPUT="${1:-atco-asr-cloud.zip}"

EXCLUDES=(
  "dataset/*"
  ".git/*"
  ".venv/*"
  "*__pycache__/*"
  ".mypy_cache/*"
  ".pytest_cache/*"
  "*.pyc"
  "results/*"
  "$OUTPUT"
)

rm -f "$OUTPUT"
zip -r "$OUTPUT" . -x "${EXCLUDES[@]}"

echo
echo "Created $OUTPUT ($(du -h "$OUTPUT" | cut -f1))"

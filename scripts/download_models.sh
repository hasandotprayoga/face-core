#!/bin/sh
# Download pinned ONNX model weights and verify SHA-256 checksums.
# Usage: scripts/download_models.sh [target_dir] [lock_file]
# License notes: see README.md "Models and licensing" (SFace weights have an UNRESOLVED commercial-use question).
set -eu
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
TARGET_DIR=${1:-"$SCRIPT_DIR/../models"}
LOCK_FILE=${2:-"$SCRIPT_DIR/models.lock"}
mkdir -p "$TARGET_DIR"

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

grep -v '^#' "$LOCK_FILE" | grep -v '^[[:space:]]*$' | while read -r name sha url license; do
  dest="$TARGET_DIR/$name"
  if [ -f "$dest" ] && [ "$(sha256_of "$dest")" = "$sha" ]; then
    echo "ok (cached)  $name  [$license]"
    continue
  fi
  echo "downloading  $name  [$license]"
  tmp="$dest.part"
  if command -v curl >/dev/null 2>&1; then curl -fsSL --retry 3 -o "$tmp" "$url"
  else wget -q -O "$tmp" "$url"; fi
  actual=$(sha256_of "$tmp")
  if [ "$actual" != "$sha" ]; then
    rm -f "$tmp"
    echo "CHECKSUM MISMATCH for $name: expected $sha got $actual" >&2
    exit 1
  fi
  mv "$tmp" "$dest"
  echo "ok (verified) $name"
done

#!/bin/sh
# Download pinned ONNX model weights and verify SHA-256 checksums.
# Usage: FACECORE_ACCEPT_MODEL_LICENSES=1 scripts/download_models.sh [target_dir] [lock_file]
# The models are third-party works, not distributed by face-core. Read DISCLAIMER.md first
# (SFace weights have an UNRESOLVED commercial-use question); setting the variable accepts their terms.
set -eu
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
TARGET_DIR=${1:-"$SCRIPT_DIR/../models"}
LOCK_FILE=${2:-"$SCRIPT_DIR/models.lock"}
mkdir -p "$TARGET_DIR"

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

NOTICE_SHOWN=
accepted() {
  if [ "${FACECORE_ACCEPT_MODEL_LICENSES:-}" = 1 ]; then
    # Shown on every download, also after acceptance, so nobody downloads unaware of the terms.
    [ -n "$NOTICE_SHOWN" ] || cat >&2 <<'MSG'
NOTICE: you accepted the model terms (FACECORE_ACCEPT_MODEL_LICENSES=1). The face models are
third-party works, not distributed by face-core; commercial use of the SFace weights is unconfirmed.
You alone are responsible for your use of them. See DISCLAIMER.md / DISCLAIMER.id.md.
MSG
    NOTICE_SHOWN=1
    return 0
  fi
  cat >&2 <<'MSG'
Download refused: the face models are third-party works and are not distributed by face-core.
Commercial use of the SFace weights is unconfirmed (undocumented training data).
Read DISCLAIMER.md or DISCLAIMER.id.md (Bahasa Indonesia), at
https://github.com/hasandotprayoga/face-core/blob/main/DISCLAIMER.md, and each model's terms.
You alone are responsible for your use of them.
To download anyway, run again with FACECORE_ACCEPT_MODEL_LICENSES=1.
MSG
  return 1
}

grep -v '^#' "$LOCK_FILE" | grep -v '^[[:space:]]*$' | while read -r name sha url license; do
  dest="$TARGET_DIR/$name"
  if [ -f "$dest" ] && [ "$(sha256_of "$dest")" = "$sha" ]; then
    echo "ok (cached)  $name  [$license]"
    continue
  fi
  accepted || exit 1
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

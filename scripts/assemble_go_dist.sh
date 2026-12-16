#!/bin/sh
# Assemble the face-core-go distribution repository.
#   scripts/assemble_go_dist.sh <version vX.Y.Z> <libs dir> <dest checkout>
# <libs dir>/<platform>/libface_core_ffi.a for each platform below (missing ones are an error).
set -eu
VERSION=$1 LIBS=$2 DEST=$3
ROOT=$(cd "$(dirname "$0")/.." && pwd)
MOD=github.com/hasandotprayoga/face-core-go
PLATFORMS="darwin-arm64 darwin-amd64 linux-amd64 linux-arm64 linux-amd64-musl linux-arm64-musl"

case "$VERSION" in v[0-9]*.[0-9]*.[0-9]*) ;; *) echo "bad version: $VERSION" >&2; exit 1 ;; esac

# Main package: sources only (no local build libs, no local-dev link file).
rm -rf "$DEST/facecore"
mkdir -p "$DEST/facecore"
(cd "$ROOT/go/facecore" && tar cf - --exclude lib --exclude local_lib.go .) | (cd "$DEST/facecore" && tar xf -)
{
  echo "module $MOD/facecore"
  echo
  echo "go 1.24"
  echo
  echo "require ("
  for p in $PLATFORMS; do echo "	$MOD/$p $VERSION"; done
  echo ")"
  echo
  echo "// Downloaded third-party models without asking the user to accept their terms."
  echo "retract v0.2.0"
} > "$DEST/facecore/go.mod"

for p in $PLATFORMS; do
  lib="$LIBS/$p/libface_core_ffi.a"
  [ -f "$lib" ] || { echo "missing $lib" >&2; exit 1; }
  pkg=$(echo "$p" | tr '-' '_')
  case "$p" in
    linux-*) extra=" -lm -ldl -lpthread" ;;
    *) extra="" ;;
  esac
  rm -rf "$DEST/$p"
  mkdir -p "$DEST/$p"
  cp "$lib" "$DEST/$p/"
  printf 'module %s/%s\n\ngo 1.24\n' "$MOD" "$p" > "$DEST/$p/go.mod"
  cat > "$DEST/$p/lib.go" <<GO
// Package $pkg holds the prebuilt face-core $VERSION static library for $p.
// It is linked through $MOD/facecore; do not import it directly.
package $pkg

/*
#cgo LDFLAGS: -L\${SRCDIR} -lface_core_ffi$extra
*/
import "C"
GO
done

cp "$ROOT/LICENSE-MIT" "$ROOT/LICENSE-APACHE" "$ROOT/DISCLAIMER.md" "$ROOT/DISCLAIMER.id.md" "$DEST/"
# Also inside the facecore module, so it is in every user's module cache next to the code.
cp "$ROOT/DISCLAIMER.md" "$ROOT/DISCLAIMER.id.md" "$DEST/facecore/"
cp "$ROOT/go/DIST_README.md" "$DEST/README.md"
echo "$VERSION" > "$DEST/VERSION"
echo "assembled $VERSION in $DEST"

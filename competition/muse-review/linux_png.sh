#!/usr/bin/env bash
# Build the encoder used by the original Pillow wheels in a private directory.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
dest="$root/.cache/halo-png"
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
cd "$build"
curl --fail --silent --show-error --retry 3 \
  https://files.pythonhosted.org/packages/25/c8/2914b13c7972dccf8774947ffe781b761b483aa190e55a4aa89886982daa/zlib_ng-1.1.0.tar.gz \
  -o source.tar.gz
echo "08a3a8468d4f130e3dc80d28ec42fcc7a878a57dfed616233e791066327d78a3  source.tar.gz" | shasum -a 256 -c -
tar -xzf source.tar.gz
cd zlib_ng-1.1.0/src/zlib_ng/zlib-ng
./configure --zlib-compat --prefix="$build/encoder"
make -j2
make install
mkdir -p "$dest/lib"
cp -L "$build/encoder/lib/libz.so.1" "$build/libz.so.1"
install -m 755 "$build/libz.so.1" "$dest/lib/libz.so.1"
LD_LIBRARY_PATH="$dest/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" python - <<'PY'
import zlib
if zlib.ZLIB_RUNTIME_VERSION != '1.3.1.zlib-ng':
    raise SystemExit(f'Unexpected zlib version {zlib.ZLIB_RUNTIME_VERSION}')
PY

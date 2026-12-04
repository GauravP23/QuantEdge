#!/usr/bin/env bash
# Fetch the ONNX Runtime C++ package from NuGet (GitHub releases are not
# reachable in this environment). Installs headers + libonnxruntime.so into
# third_party/onnxruntime.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${ORT_VERSION:-1.32.0}"
DEST="$ROOT/third_party/onnxruntime"
URL="https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${VERSION}/microsoft.ml.onnxruntime.${VERSION}.nupkg"

if [[ -f "$DEST/lib/libonnxruntime.so" && -f "$DEST/include/onnxruntime_cxx_api.h" ]]; then
  ln -sf libonnxruntime.so "$DEST/lib/libonnxruntime.so.1"
  echo "ONNX Runtime ${VERSION} already present at $DEST"
  exit 0
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
echo "Downloading Microsoft.ML.OnnxRuntime ${VERSION}..."
curl -fsSL "$URL" -o "$TMP/ort.nupkg"
unzip -q "$TMP/ort.nupkg" -d "$TMP/pkg"
mkdir -p "$DEST/include" "$DEST/lib"
cp "$TMP"/pkg/build/native/include/*.h "$DEST/include/"
cp "$TMP"/pkg/runtimes/linux-x64/native/libonnxruntime.so "$DEST/lib/"
cp "$TMP"/pkg/runtimes/linux-x64/native/libonnxruntime_providers_shared.so "$DEST/lib/" 2>/dev/null || true
# The NuGet binary carries SONAME libonnxruntime.so.1; provide the linker/runtime alias.
ln -sf libonnxruntime.so "$DEST/lib/libonnxruntime.so.1"
echo "ONNX Runtime ${VERSION} installed in $DEST"

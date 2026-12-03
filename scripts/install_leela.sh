#!/usr/bin/env bash
# Install lc0's Python bindings (lczero.backends) and fetch Leela network 791556
# for the leela-791556-* players. The network goes to
# data/engines_cache/leela/791556.pb.gz.
# Needs git, a C++17 compiler and a BLAS (Accelerate on macOS; libopenblas-dev on
# Debian/Ubuntu). Installs into the Python that runs this script's `python3`.
# Usage: scripts/install_leela.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LC0_TAG="v0.32.1"
NET="791556.pb.gz"  # Bundled with every lc0 release since v0.29
NET_SHA256="b1c7047582a8ad37620849bf328935cb46f2ccbbecb7f2696c30c6b913ed690d"
DEST="$ROOT/data/engines_cache/leela"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

if ! python3 -c "import lczero.backends" 2>/dev/null; then
  git clone --quiet --depth 1 --branch "$LC0_TAG" --recurse-submodules \
    https://github.com/LeelaChessZero/lc0.git "$WORK/lc0"
  SETUP_ARGS=("-Csetup-args=-Dgtest=false")
  # Debian/Ubuntu keep OpenBLAS headers outside lc0's default search path.
  for dir in /usr/include/x86_64-linux-gnu/openblas-pthread /usr/include/aarch64-linux-gnu/openblas-pthread; do
    if [ -f "$dir/cblas.h" ]; then
      SETUP_ARGS+=("-Csetup-args=-Dopenblas_include=$dir" "-Csetup-args=-Dopenblas_libdirs=${dir/include/lib}")
    fi
  done
  [ -f /usr/include/eigen3/Eigen/Core ] && export CXXFLAGS="${CXXFLAGS:-} -I/usr/include/eigen3"
  python3 -m pip install meson-python meson ninja
  python3 -m pip install --no-build-isolation "${SETUP_ARGS[@]}" "$WORK/lc0"
fi

mkdir -p "$DEST"
if ! echo "$NET_SHA256  $DEST/$NET" | shasum -a 256 -c - >/dev/null 2>&1; then
  curl -fsSL -o "$WORK/lc0.zip" \
    "https://github.com/LeelaChessZero/lc0/releases/download/$LC0_TAG/lc0-$LC0_TAG-windows-cpu-openblas.zip"
  python3 -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extract('$NET', sys.argv[2])" "$WORK/lc0.zip" "$DEST"
  echo "$NET_SHA256  $DEST/$NET" | shasum -a 256 -c -
fi

python3 - "$DEST/$NET" <<'EOF'
import sys
from lczero.backends import Backend, GameState, Weights
backend = Backend(weights=Weights(sys.argv[1]))
(output,) = backend.evaluate(GameState().as_input(backend))
print(f"lczero.backends OK: start position Q = {output.q():+.3f}")
EOF
echo "Leela network ready at $DEST/$NET"

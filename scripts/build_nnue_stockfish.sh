#!/usr/bin/env bash
# Build Stockfish 19 with the `nnuemoves` UCI command for the stockfish-nnue-*
# players into data/engines_cache/stockfish-19-nnuemoves/stockfish.
# Needs git, make and a C++17 compiler. Usage: scripts/build_nnue_stockfish.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/data/engines_cache/stockfish-19-nnuemoves"
NET="nn-1a298aa575a0.nnue"  # Stockfish 19's default network
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

git clone --quiet --depth 1 --branch sf_19 https://github.com/official-stockfish/Stockfish.git "$WORK/Stockfish"
python3 "$ROOT/scripts/patch_stockfish_nnuemoves.py" "$WORK/Stockfish/src"
# `make build` fetches and verifies the default network.
make -C "$WORK/Stockfish/src" -j "$(getconf _NPROCESSORS_ONLN)" build ARCH=native

mkdir -p "$DEST"
install -m 0755 "$WORK/Stockfish/src/stockfish" "$DEST/stockfish"
printf 'position startpos\nnnuemoves\nquit\n' | "$DEST/stockfish" | grep -q "nnuemoves done"
echo "Built $DEST/stockfish (network $NET)"

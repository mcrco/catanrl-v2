#!/bin/sh
# Clone and build Clairo (github.com/jho925/clairo, GPL-3.0) at the commit tools/clairo was
# written against, into a folder outside this repository (default ~/.cache/catanrl-clairo):
#   repo/   the clone (its simulator/src/fast is ported from a repository without a licence:
#           nothing of the clone is copied into catanrl-v2)
#   venv/   Clairo's own Python environment (its simulator is another build of cppanatron and
#           cannot be installed beside ours)
# Usage: sh tools/clairo/setup.sh [DEST]
#   TORCH_INDEX=https://download.pytorch.org/whl/cpu sh tools/clairo/setup.sh   # a CPU-only torch
# Needs git, uv, cmake and a C++20 compiler.
set -eu
COMMIT=7e4289422ac06a5cec29aacdbcbe961fd4ef77ac
MAIN_SHA=4e66cc02ae324d89e1f29952e035c1392f4eec65d554f69f38d93a9e48acf1a6
OPENER_SHA=87b4ed6c0669562094f148cdb0eb197851a2ec5d11fa27c791cb53b490041699
DEST="${1:-$HOME/.cache/catanrl-clairo}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"
mkdir -p "$DEST"
if [ ! -d "$DEST/repo/.git" ]; then
    git clone https://github.com/jho925/clairo "$DEST/repo"
fi
git -C "$DEST/repo" -c advice.detachedHead=false checkout -q "$COMMIT"
echo "$MAIN_SHA  $DEST/repo/weights/ema_12000.pt" | sha256sum -c -
echo "$OPENER_SHA  $DEST/repo/weights/ema_opener_12000.pt" | sha256sum -c -
[ -x "$DEST/venv/bin/python" ] || uv venv "$DEST/venv" --python 3.11
uv pip install --python "$DEST/venv/bin/python" 'numpy>=1.26'
uv pip install --python "$DEST/venv/bin/python" torch --index-url "$TORCH_INDEX"
# -Werror off: a newer compiler's new warnings would fail the build.
uv pip install --python "$DEST/venv/bin/python" "$DEST/repo/simulator" -C cmake.define.CPPANATRON_WERROR=OFF
(cd "$DEST" && "$DEST/venv/bin/python" -I -c "import cppanatron, torch; from cppanatron.mirror import Mirror; print('Clairo simulator built; torch', torch.__version__)")

#!/usr/bin/env bash
# setup.sh — one-time setup: Python environment, dependencies, Cifrar-R build,
# pretrained checkpoint, self-test.
#
#   ./setup.sh                   # uses python3 from PATH
#   PYTHON=python3.10 ./setup.sh

set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3}
CKPT=pretrained/CelebAMask-HQ-512x512.pt
CKPT_URL=https://github.com/seasonSH/SemanticStyleGAN/releases/download/1.0.0/CelebAMask-HQ-512x512.pt

echo "==> 1/5 Python environment (.venv)"
if [[ ! -d .venv ]]; then
    "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip --quiet

echo "==> 2/5 Dependencies"
python -m pip install -r requirements.txt --quiet

echo "==> 3/5 Building the Cifrar-R module"
./build_cifrar_r.sh

echo "==> 4/5 Pretrained SemanticStyleGAN checkpoint (374 MB)"
if [[ -f "$CKPT" ]]; then
    echo "  already present: $CKPT"
else
    mkdir -p pretrained
    curl -L --retry 3 -o "$CKPT.part" "$CKPT_URL"
    mv "$CKPT.part" "$CKPT"
fi

echo "==> 5/5 Self-test (no GPU / checkpoint needed)"
python test_cifrar_r.py

echo ""
echo "✓ Setup complete.  Activate the environment with:  source .venv/bin/activate"
echo "  then see README.md → 'How to run'."

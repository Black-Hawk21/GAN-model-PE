#!/usr/bin/env bash
# build_cifrar_r.sh — Compile cifrar_r.cpp into the `cifrar_r` Python extension
#
# Run once from the project root (with the project's Python environment active):
#   ./build_cifrar_r.sh

set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -f cifrar_r.cpp ]]; then
    echo "✗ cifrar_r.cpp not found in $(pwd)"
    exit 1
fi

echo "==> Checking / installing pybind11..."
python3 -m pip install pybind11 --quiet

PYBIND_INC=$(python3 -m pybind11 --includes)
EXT_SUFFIX=$(python3 -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
OUTPUT="cifrar_r${EXT_SUFFIX}"

# macOS: Python symbols are resolved when the module is imported, not at link time
LINK_FLAGS=""
if [[ "$(uname)" == "Darwin" ]]; then
    LINK_FLAGS="-undefined dynamic_lookup"
fi

echo "==> Compiling cifrar_r.cpp → ${OUTPUT}"
c++ -O3 -shared -std=c++17 -fPIC \
    -DPYBIND11_BUILD \
    ${PYBIND_INC} \
    cifrar_r.cpp \
    ${LINK_FLAGS} \
    -o "${OUTPUT}"

echo "==> Smoke test"
python3 - <<'PYEOF'
import numpy as np
import cifrar_r

msg, seed, nonce = b"hello GAN-SeCom latent", 42, 7
tx = cifrar_r.encrypt(msg, seed, nonce, 1)
r = cifrar_r.decrypt(tx, seed, nonce, 1, len(msg) * 8)
assert r.plaintext == msg and not r.tampered
print("  ✓ encrypt → decrypt round-trip OK")

junk = np.random.default_rng(0).integers(0, 2, 300).astype(np.uint8)
flooded = np.concatenate([tx[:len(tx) // 2], junk, tx[len(tx) // 2:]])
r = cifrar_r.decrypt(flooded, seed, nonce, 1, len(msg) * 8)
assert r.plaintext == msg and r.tampered
print("  ✓ 300 junk bits inserted: data recovered, attack flagged")

r = cifrar_r.decrypt(tx, seed + 1, nonce, 1, len(msg) * 8)
assert not any(r.chunk_ok)
print("  ✓ wrong key rejected")
PYEOF

echo ""
echo "✓ cifrar_r module is ready."

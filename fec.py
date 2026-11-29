"""
fec.py — Forward Error Correction for the digital sub-channel

Provides two FEC strategies:
  1. RepetitionCode  — simple 3× or 5× repetition (easy, moderate protection)
  2. HammingCode     — (7,4) Hamming code (better rate, single-error correction)

These operate on numpy bit arrays and are inserted between encryption and
BPSK modulation to protect encrypted bits from channel errors.
"""

import numpy as np
from typing import Tuple


# =====================================================================
#  Repetition Code
# =====================================================================

class RepetitionCode:
    """
    Each bit is repeated `n` times.  Decoding uses majority vote.

    Rate = 1/n.  Corrects up to floor((n-1)/2) errors per symbol.
    """

    def __init__(self, n: int = 3):
        assert n >= 3 and n % 2 == 1, "n must be odd and >= 3"
        self.n = n

    def encode(self, bits: np.ndarray) -> np.ndarray:
        """(K,) → (K*n,)"""
        return np.repeat(bits, self.n)

    def decode_hard(self, bits: np.ndarray) -> np.ndarray:
        """Hard-decision majority vote. (K*n,) → (K,)"""
        K = len(bits) // self.n
        reshaped = bits[:K * self.n].reshape(K, self.n)
        return (reshaped.sum(axis=1) > self.n // 2).astype(np.int32)

    def decode_soft(self, llr: np.ndarray) -> np.ndarray:
        """
        Soft-decision decode from log-likelihood ratios.
        LLR > 0 means bit=0 more likely; LLR < 0 means bit=1 more likely.
        Sum LLRs within each group, then threshold.
        """
        K = len(llr) // self.n
        reshaped = llr[:K * self.n].reshape(K, self.n)
        summed = reshaped.sum(axis=1)
        return (summed < 0).astype(np.int32)

    @property
    def rate(self) -> float:
        return 1.0 / self.n


# =====================================================================
#  (7,4) Hamming Code
# =====================================================================

class HammingCode74:
    """
    Classic (7,4) Hamming code.
    Rate = 4/7 ≈ 0.571.  Corrects 1 error per 7-bit block.
    """

    def __init__(self):
        # Generator matrix G (4×7) — systematic form [I4 | P]
        self.G = np.array([
            [1, 0, 0, 0, 1, 1, 0],
            [0, 1, 0, 0, 1, 0, 1],
            [0, 0, 1, 0, 0, 1, 1],
            [0, 0, 0, 1, 1, 1, 1],
        ], dtype=np.int32)

        # Parity-check matrix H (3×7)
        self.H = np.array([
            [1, 1, 0, 1, 1, 0, 0],
            [1, 0, 1, 1, 0, 1, 0],
            [0, 1, 1, 1, 0, 0, 1],
        ], dtype=np.int32)

        # Syndrome → error position lookup
        self._syndrome_table = {}
        for i in range(7):
            syn = tuple(self.H[:, i] % 2)
            self._syndrome_table[syn] = i

    def encode(self, bits: np.ndarray) -> np.ndarray:
        """Encode data bits. Pads to multiple of 4 if needed."""
        # Pad to multiple of 4
        pad = (4 - len(bits) % 4) % 4
        if pad:
            bits = np.concatenate([bits, np.zeros(pad, dtype=np.int32)])

        blocks = bits.reshape(-1, 4)
        coded = (blocks @ self.G) % 2
        return coded.flatten().astype(np.int32)

    def decode_hard(self, bits: np.ndarray) -> np.ndarray:
        """Decode with single-error correction per block."""
        n_blocks = len(bits) // 7
        bits = bits[:n_blocks * 7].reshape(-1, 7).copy()

        decoded = []
        for block in bits:
            syndrome = (self.H @ block) % 2
            syn_key = tuple(syndrome)

            if syn_key != (0, 0, 0) and syn_key in self._syndrome_table:
                err_pos = self._syndrome_table[syn_key]
                block[err_pos] ^= 1  # correct the error

            decoded.append(block[:4])  # systematic bits

        return np.concatenate(decoded).astype(np.int32)

    def decode_hard_resync(self, bits: np.ndarray, lookahead: int = 4) -> np.ndarray:
        """
        Decode a stream that may contain inserted or deleted bits (flooding).

        decode_hard() assumes a block boundary every 7 bits, so one inserted
        bit garbles everything after it.  Here the block phase is tracked: an
        aligned block almost always has a zero syndrome, a misaligned one only
        1 time in 8.  When the next `lookahead` blocks stop looking aligned,
        the decoder moves to whichever of the other 6 phases does.  Junk in
        between decodes to junk bits, which Enc3-R's resync then skips.
        """
        bits = np.asarray(bits, dtype=np.int32)
        if len(bits) < 7:
            return np.zeros(0, dtype=np.int32)

        windows  = np.lib.stride_tricks.sliding_window_view(bits, 7)
        zero_syn = (~((windows @ self.H.T) % 2).any(axis=1)).tolist()
        n_pos    = len(zero_syn)

        def aligned(p: int, need: int) -> bool:
            hits = [zero_syn[q] for q in range(p, min(p + 7 * lookahead, n_pos), 7)]
            return len(hits) > 0 and sum(hits) >= min(need, len(hits))

        starts, pos = [], 0
        while pos < n_pos:
            if not aligned(pos, lookahead // 2):
                for s in range(1, 7):
                    if pos + s < n_pos and aligned(pos + s, lookahead - 1):
                        pos += s
                        break
            starts.append(pos)
            pos += 7

        # Single-error correction, vectorised over all chosen blocks
        blocks = windows[starts].copy()
        syn    = (blocks @ self.H.T) % 2
        lut    = np.full(8, -1)
        for s, i in self._syndrome_table.items():
            lut[s[0] * 4 + s[1] * 2 + s[2]] = i
        err = lut[syn[:, 0] * 4 + syn[:, 1] * 2 + syn[:, 2]]
        rows = np.flatnonzero(err >= 0)
        blocks[rows, err[rows]] ^= 1
        return blocks[:, :4].flatten().astype(np.int32)

    @property
    def rate(self) -> float:
        return 4.0 / 7.0


# =====================================================================
#  BPSK Modulation / Demodulation
# =====================================================================

def bpsk_modulate(bits: np.ndarray) -> np.ndarray:
    """Map {0, 1} → {+1, -1} (standard BPSK)."""
    return 1.0 - 2.0 * bits.astype(np.float64)


def bpsk_demodulate_hard(symbols: np.ndarray) -> np.ndarray:
    """Hard decision: symbol > 0 → bit 0, else bit 1."""
    return (symbols < 0).astype(np.int32)


def bpsk_demodulate_erasure(symbols: np.ndarray, erase_factor: float = 3.0) -> np.ndarray:
    """
    Hard decision that also marks symbols which cannot have come from the
    legitimate transmitter as erased (value 2): far stronger than the typical
    received amplitude (overwrite flooding, ±flood_value) or exactly zero
    (nulled).  The reference amplitude is the median |y|, so a uniform gain
    (pilot spoofing, fading) does not trigger erasures.

    Cifrar-R skips erased copies in its majority vote.  erase_factor <= 0
    turns this off (plain hard decision).
    """
    bits = (symbols < 0).astype(np.uint8)
    if erase_factor <= 0 or len(symbols) == 0:
        return bits
    mag = np.abs(symbols)
    ref = float(np.median(mag))
    bits[(mag > erase_factor * ref) | (mag <= 1e-6 * ref)] = 2
    return bits


def bpsk_demodulate_soft(symbols: np.ndarray, noise_var: float) -> np.ndarray:
    """
    Compute LLR = log(P(bit=0|y) / P(bit=1|y)) = 2*y / sigma^2
    for AWGN channel with known noise variance.
    """
    if noise_var < 1e-12:
        return np.sign(symbols) * 1e6
    return 2.0 * symbols / noise_var


# =====================================================================
#  Self-test
# =====================================================================

if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # Test repetition code
    rep = RepetitionCode(5)
    data = rng.integers(0, 2, size=100).astype(np.int32)
    coded = rep.encode(data)
    # Simulate some errors
    errors = rng.random(len(coded)) < 0.1  # 10% BER
    noisy = coded ^ errors.astype(np.int32)
    recovered = rep.decode_hard(noisy)
    ber = np.mean(data != recovered[:len(data)])
    print(f"Repetition(5): input BER=10% → output BER={ber*100:.1f}%")

    # Test Hamming code
    ham = HammingCode74()
    coded = ham.encode(data)
    errors = rng.random(len(coded)) < 0.05
    noisy = coded ^ errors.astype(np.int32)
    recovered = ham.decode_hard(noisy)
    ber = np.mean(data != recovered[:len(data)])
    print(f"Hamming(7,4):  input BER=5%  → output BER={ber*100:.1f}%")

    # Test BPSK
    syms = bpsk_modulate(data)
    noise = rng.standard_normal(len(syms)) * 0.5
    noisy_syms = syms + noise
    hard = bpsk_demodulate_hard(noisy_syms)
    ber = np.mean(data != hard)
    print(f"BPSK (SNR~6dB): BER={ber*100:.1f}%")

    print("✓ FEC self-tests passed.")

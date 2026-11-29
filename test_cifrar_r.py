"""
test_cifrar_r.py -- CPU-only checks for the Cifrar-R secure link.

No GAN checkpoint or GPU needed.  Needs the compiled module (./build_cifrar_r.sh).

    python test_cifrar_r.py          # unit checks + attack table (small latent)
    python test_cifrar_r.py --full   # also the attack table at real latent size (28x512)

Also works under pytest:  pytest test_cifrar_r.py
"""

import argparse
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import cifrar_r
from channel_attacks import ATTACK_REGISTRY, build_attack
from secure_channel import SecureLatentLink
from secure_channel_r import CifrarRLatentLink

SHAPE = (4, 64)          # small stand-in for (n_latent, 512)
FULL_SHAPE = (28, 512)   # CelebAMask-HQ-512 W+ latent


class AWGN(nn.Module):
    """Same maths as AWGN_Channel in main.py / evaluate.py."""
    def __init__(self, snr_db):
        super().__init__()
        self.std = 10 ** (-0.05 * snr_db)

    def forward(self, x):
        return x + torch.randn_like(x) * self.std


class Identity(nn.Module):
    def forward(self, x):
        return x


def latent(batch=1, shape=SHAPE, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((batch, *shape), generator=g)
    return x / x.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()   # PowerNormalize


def attack_args(name):
    return argparse.Namespace(
        attack=name, attack_power=10.0, flood_ratio=0.3, flood_value=5.0,
        replay_delay=1, spoof_gain=2.0, fading_type="rayleigh", rician_k=1.0,
        null_ratio=0.3, interleave_seed=0,
        burst_len=256, burst_rate=2.0, delete_rate=1.0, flip_rate=1.0, flip_run=5,
    )


def link(scheme, attack_name="none", **kw):
    lk = CifrarRLatentLink(seed=7, scheme=scheme, **kw)
    lk.reverse_attack = build_attack(attack_args(attack_name))
    return lk


def max_quant_err(x, y, bits=8):
    step = max(float(s.max() - s.min()) for s in x) / ((1 << bits) - 1)
    return float((x - y).abs().max()) / step


# ─────────────────────────────────────────────────────────────────────────────
# Cipher module
# ─────────────────────────────────────────────────────────────────────────────

def test_cipher_flood_and_erasures():
    rng = np.random.default_rng(0)
    msg = rng.integers(0, 256, 512, dtype=np.uint8).tobytes()
    coded = np.repeat(cifrar_r.encrypt(msg, 7, 1, 1), 5)
    flooded = np.concatenate([coded[:9000], rng.integers(0, 2, 777).astype(np.uint8), coded[9000:]])
    r = cifrar_r.decrypt(flooded, 7, 1, 1, len(msg) * 8, rep=5)
    assert r.plaintext == msg and r.skipped_bits == 777
    erased = coded.copy()
    erased[rng.random(len(erased)) < 0.2] = 2
    r = cifrar_r.decrypt(erased, 7, 1, 1, len(msg) * 8, rep=5)
    assert r.chunks_lost <= 2


def test_forgery_and_replay_rejected():
    msg = b"x" * 64
    assert not any(cifrar_r.decrypt(cifrar_r.encrypt(msg, 8, 1, 1), 7, 1, 1, 512).chunk_ok)
    assert not any(cifrar_r.decrypt(cifrar_r.encrypt(msg, 7, 1, 1), 7, 2, 1, 512).chunk_ok)


# ─────────────────────────────────────────────────────────────────────────────
# Latent link
# ─────────────────────────────────────────────────────────────────────────────

def test_clean_roundtrip():
    for scheme in ("cifrar_r", "cifrar_r_arq"):
        lk = link(scheme)
        x = latent(batch=3)
        y, reps = lk(x, Identity(), Identity())
        assert [r.status for r in reps] == ["ok"] * 3, scheme
        assert y.shape == x.shape and y.dtype == x.dtype
        assert max_quant_err(x, y) <= 0.5 + 1e-4
        assert lk.stats.summary()["link_ber"] == 0.0


def test_16bit_is_finer():
    x = latent()
    y8, _ = link("cifrar_r", quant_bits=8)(x, Identity(), Identity())
    y16, _ = link("cifrar_r", quant_bits=16)(x, Identity(), Identity())
    assert float((x - y16).abs().max()) < float((x - y8).abs().max()) / 50


def test_wrong_key_rejected():
    for scheme in ("cifrar_r", "cifrar_r_arq"):
        lk = link(scheme)
        lk.seed = 7
        # receiver and sender share one object here, so mismatch the key mid-way:
        # encrypt with 7, decrypt with 8 via a monkeypatched module function
        real_decrypt = cifrar_r.decrypt
        try:
            cifrar_r_protocol = sys.modules["cifrar_r_protocol"]
            cifrar_r_protocol.cifrar_r.decrypt = (
                lambda rx, seed, *a, **k: real_decrypt(rx, seed + 1, *a, **k))
            y, reps = lk(latent(), Identity(), Identity())
        finally:
            cifrar_r_protocol.cifrar_r.decrypt = real_decrypt
        assert not reps[0].accepted and float(y.abs().max()) == 0.0, scheme


def test_insertion_flood_cifrar_fails_cifrar_r_recovers():
    torch.manual_seed(1)
    x = latent(batch=3)
    att = build_attack(attack_args("bit_insertion"))
    _, reps = SecureLatentLink(seed=7)(x, AWGN(20), att)
    assert not any(r.accepted for r in reps)               # original Cifrar
    y, reps = link("cifrar_r_arq", "bit_insertion")(x, AWGN(20), att)
    assert all(r.accepted and r.important_ok for r in reps)
    assert max_quant_err(x, y) < 9      # high 4 bits exact: off by < 1/16 of the range


def test_lost_ack_keeps_verified_chunks():
    """Every ACK of the first round is lost: chunks verified there stay verified."""
    class DropFirstAcks(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, x):
            self.calls += 1                           # reverse calls: 1 = HELLO-ACK
            return -x if self.calls in (2, 3) else x  # 2, 3 = first ACKs

    lk = link("cifrar_r_arq")
    lk.reverse_attack = DropFirstAcks()
    x = latent()
    y, reps = lk(x, Identity(), Identity())
    assert reps[0].accepted and reps[0].important_ok and max_quant_err(x, y) <= 0.5 + 1e-4


# ─────────────────────────────────────────────────────────────────────────────
# Attack table
# ─────────────────────────────────────────────────────────────────────────────

# outcome per (attack, scheme): "ok" = accepted with important bits intact,
# "accept" = accepted, "most" = at least 2 of 3 accepted, "down" = rejected /
# link down, "first" = only the first
# image gets through (replay of earlier frames is rejected)
EXPECTED = {
    #  attack            cifrar_r   cifrar_r_arq
    "none":           ("ok",     "ok"),
    "pilot_spoofing": ("ok",     "ok"),
    "fading":         ("ok",     "ok"),
    "jamming":        ("down",   "down"),
    # 30 % of symbols overwritten / zeroed: erased; one-way has no resends,
    # so a few images can lose every header copy — ARQ resends instead
    "bit_flooding":   ("most",   "ok"),
    "eavesdrop_null": ("most",   "ok"),
    "interleave":     ("down",   "down"),
    # every transmission arrives one step late: in the first session a late
    # copy of a genuine resend is still authentic; older sessions fail the MAC
    "replay":         ("first",  "first"),
    "bit_insertion":  ("accept", "ok"),     # one-way: close bursts can cost a chunk
    "bit_deletion":   ("ok",     "ok"),
    "targeted_flip":  ("accept", "ok"),
}


def _outcome_ok(want, reps):
    if want == "ok":
        return all(r.accepted and r.important_ok for r in reps)
    if want == "accept":
        return all(r.accepted for r in reps)
    if want == "most":
        return sum(r.accepted for r in reps) >= 2 * len(reps) / 3
    if want == "down":
        return not any(r.accepted for r in reps)
    return [r.accepted for r in reps] == [True] + [False] * (len(reps) - 1)


def attack_table(shape=SHAPE, batch=3, snr=20, verbose=False):
    torch.manual_seed(0)
    rows = []
    for name in ATTACK_REGISTRY:
        for k, scheme in enumerate(("cifrar_r", "cifrar_r_arq")):
            lk = link(scheme, name)
            t0 = time.time()
            _, reps = lk(latent(batch=batch, shape=shape), AWGN(snr), build_attack(attack_args(name)))
            want = EXPECTED[name][k]
            ok = _outcome_ok(want, reps)
            rows.append((name, scheme, lk.stats.summary(), [r.status for r in reps], ok,
                         (time.time() - t0) / batch))
            assert ok, f"{name} / {scheme}: {[str(r) for r in reps]}"
    if verbose:
        print(f"\n  {'attack':<15}{'scheme':<14}{'accepted':>9}{'important':>10}{'chunk loss':>11}"
              f"{'RTT':>5}{'s/img':>7}  statuses")
        for name, scheme, s, st, _, dt in rows:
            print(f"  {name:<15}{scheme:<14}{s['accepted']:>5}/{s['packets']:<3}"
                  f"{s['important_ok']:>10.0%}{s['chunk_loss']:>11.4f}{s['round_trips']:>5.1f}"
                  f"{dt:>7.2f}  {st}")


def test_attack_table(verbose=False):
    attack_table(verbose=verbose)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t0 = time.time()
        t(verbose=True) if t is test_attack_table else t()
        print(f"PASS  {t.__name__}  ({time.time() - t0:.1f}s)")
    if "--full" in sys.argv:
        print(f"\n  full-size latent {FULL_SHAPE}, 15 dB")
        attack_table(shape=FULL_SHAPE, batch=2, snr=15, verbose=True)
    print("\nall checks passed")

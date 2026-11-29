"""
compare_ciphers.py -- Cifrar vs Cifrar-R vs Cifrar-R + ARQ under every attack

Link-level comparison at the real latent size (28 x 512), no GAN checkpoint
needed.  Each image's latent goes through the secure link and is compared
with its clean quantised version:

  accepted   latent passed on to the generator (not rejected / link down)
  exact      every quantised value delivered bit-perfect
  important  high half of every quantised value intact
  NMSE       latent error vs the clean quantised latent (dB, lower is better)
  ksym       BPSK symbols per image, both directions (thousands)
  s/img      CPU time per image for the link

    python compare_ciphers.py                       # all attacks, 15 dB
    python compare_ciphers.py --snr 10 --packets 5
    python compare_ciphers.py --attacks none bit_flooding bit_insertion --save results/compare.md
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from channel_attacks import ATTACK_REGISTRY, build_attack
from secure_channel import LatentQuantizer, SecureLatentLink
from secure_channel_r import CifrarRLatentLink

CIPHERS = ("cifrar", "cifrar_r", "cifrar_r_arq")


class AWGN(nn.Module):
    """Same maths as AWGN_Channel in main.py / evaluate.py."""
    def __init__(self, snr_db):
        super().__init__()
        self.std = 10 ** (-0.05 * snr_db)

    def forward(self, x):
        return x + torch.randn_like(x) * self.std


def attack_args(a, name):
    ns = argparse.Namespace(**vars(a))
    ns.attack = name
    return ns


def make_link(cipher, a):
    if cipher == "cifrar":
        return SecureLatentLink(seed=a.cipher_seed, quant_bits=a.quant_bits)
    link = CifrarRLatentLink(seed=a.cipher_seed, quant_bits=a.quant_bits, scheme=cipher,
                             fec=a.fec, fec_n=a.fec_n, max_rounds=a.max_rounds,
                             erase_factor=a.erase_factor)
    return link


def latent_metrics(x, y, bits):
    q = LatentQuantizer(bits)
    half = bits // 2
    exact = important = 0
    err = ref = 0.0
    for xi, yi in zip(x, y):
        raw, lo, hi = q.quantise(xi)
        zq = q.dequantise(raw, lo, hi, xi.shape, xi.device)
        step = ((hi - lo) or 1.0) / q.levels
        q_ref = ((zq - lo) / step).round().long()
        q_rx = ((yi - lo) / step).round().clamp(0, q.levels).long()
        exact += int((q_rx == q_ref).all())
        important += int(((q_rx >> half) == (q_ref >> half)).all())
        err += float((yi - zq).pow(2).sum())
        ref += float(zq.pow(2).sum())
    nmse = 10 * math.log10(err / ref) if err > 0 else float("-inf")
    return exact / len(x), important / len(x), nmse


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--snr", type=float, default=15.0)
    p.add_argument("--packets", type=int, default=3, help="images (latents) per attack")
    p.add_argument("--attacks", nargs="+", default=list(ATTACK_REGISTRY), choices=list(ATTACK_REGISTRY))
    p.add_argument("--ciphers", nargs="+", default=list(CIPHERS), choices=list(CIPHERS))
    p.add_argument("--cipher_seed", type=int, default=42)
    p.add_argument("--quant_bits", type=int, default=8, choices=[8, 16])
    p.add_argument("--fec", type=str, default="repetition")
    p.add_argument("--fec_n", type=int, default=5)
    p.add_argument("--max_rounds", type=int, default=6)
    p.add_argument("--erase_factor", type=float, default=3.0)
    # attack parameters (same defaults as main.py / evaluate.py)
    p.add_argument("--attack_power", type=float, default=10.0)
    p.add_argument("--flood_ratio", type=float, default=0.3)
    p.add_argument("--flood_value", type=float, default=5.0)
    p.add_argument("--replay_delay", type=int, default=1)
    p.add_argument("--spoof_gain", type=float, default=2.0)
    p.add_argument("--fading_type", type=str, default="rayleigh")
    p.add_argument("--rician_k", type=float, default=1.0)
    p.add_argument("--null_ratio", type=float, default=0.3)
    p.add_argument("--interleave_seed", type=int, default=0)
    p.add_argument("--burst_len", type=int, default=256)
    p.add_argument("--burst_rate", type=float, default=2.0)
    p.add_argument("--delete_rate", type=float, default=1.0)
    p.add_argument("--flip_rate", type=float, default=1.0)
    p.add_argument("--flip_run", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", type=str, default=None, help="write the table as Markdown (+ .json)")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    g = torch.Generator().manual_seed(a.seed)
    x = torch.randn((a.packets, 28, 512), generator=g)
    x = x / x.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()          # PowerNormalize

    print(f"\nlatent (28, 512) x {a.packets} images, AWGN {a.snr} dB, "
          f"Cifrar-R FEC {a.fec}({a.fec_n}), {a.quant_bits}-bit\n")
    head = (f"| {'attack':<15} | {'cipher':<13} | {'accepted':>8} | {'exact':>6} | {'important':>9} "
            f"| {'NMSE dB':>8} | {'ksym':>8} | {'s/img':>6} |")
    rule = "|" + "|".join("-" * (len(c)) for c in head.split("|")[1:-1]) + "|"
    lines = [head, rule]
    print(head)
    print(rule)
    rows = []
    for name in a.attacks:
        for cipher in a.ciphers:
            link = make_link(cipher, a)
            if cipher != "cifrar":
                link.reverse_attack = build_attack(attack_args(a, name))
            t0 = time.time()
            y, reps = link(x, AWGN(a.snr), build_attack(attack_args(a, name)))
            dt = (time.time() - t0) / a.packets
            exact, important, nmse = latent_metrics(x, y, a.quant_bits)
            s = link.stats.summary()
            row = {"attack": name, "cipher": cipher, "accepted": s["accepted"] / s["packets"],
                   "exact": exact, "important": important, "nmse_db": nmse,
                   "ksym": s["channel_uses"] / 1000, "sec_per_image": dt}
            rows.append(row)
            line = (f"| {name:<15} | {cipher:<13} | {row['accepted']:>8.0%} | {exact:>6.0%} | "
                    f"{important:>9.0%} | {nmse:>8.1f} | {row['ksym']:>8.0f} | {dt:>6.2f} |")
            print(line)
            lines.append(line)

    if a.save:
        out = Path(a.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(f"AWGN {a.snr} dB, {a.packets} latents (28x512) per row\n\n" + "\n".join(lines) + "\n")
        out.with_suffix(".json").write_text(json.dumps(
            {"args": vars(a), "results": rows}, indent=2,
            default=lambda v: None if v == float("-inf") else v))
        print(f"\nsaved → {out}")


if __name__ == "__main__":
    main()

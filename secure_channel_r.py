"""
secure_channel_r.py
===================
Call-based bridge that routes the GAN-SeCom latent through Cifrar-R, the
flood-resistant version of Cifrar.  Drop-in alternative to
``secure_channel.SecureLatentLink``: same call, same ``stats`` interface.

Per-image signal path
---------------------
    TX  latent -> quantise -> Cifrar-R encrypt -> FEC (repeat n×) -> BPSK
    CH  -> AWGN_Channel -> channel attack          (the project's own nn.Modules)
    RX  -> erasure-aware hard decision -> Cifrar-R resync + verify -> dequantise

Schemes
-------
* ``"cifrar_r"``     one-way: [header × 3 | latent] in one frame, unverifiable
                     chunks become erasures (midpoint fill).
* ``"cifrar_r_arq"`` handshake + importance-aware ARQ (cifrar_r_protocol.py):
                     header and the high half of every value are re-sent until
                     acknowledged, the low half is best effort.  Needs a return
                     channel; the reverse direction uses ``reverse_attack``.

Usage
-----
    from secure_channel_r import CifrarRLatentLink

    link = CifrarRLatentLink(seed=42, scheme="cifrar_r_arq")
    link.reverse_attack = build_attack(args)          # optional, ARQ only
    rx_latent, reports = link(tx_latent, channel, attack)
    print(link.stats)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from cifrar_r_protocol import CHUNK_BITS, ONEWAY_HEADER_BYTES, LinkDirection, SecureLink, send_oneway
from fec import HammingCode74, RepetitionCode
from secure_channel import LatentQuantizer

__all__ = ["CifrarRLatentLink", "PacketReportR", "LinkStatsR", "SCHEMES", "FEC_TYPES"]

SCHEMES = ("cifrar_r", "cifrar_r_arq")
FEC_TYPES = ("repetition", "hamming", "none")


def build_fec(fec_type: str, fec_n: int = 5):
    if fec_type == "repetition":
        return RepetitionCode(fec_n)
    if fec_type == "hamming":
        return HammingCode74()
    if fec_type == "none":
        return None
    raise ValueError(f"fec must be one of {FEC_TYPES}, got {fec_type}")


def _torch_channel(channel: nn.Module, attack: nn.Module, device) -> callable:
    """numpy BPSK symbols -> project channel + attack (torch, shape (1, N)) -> numpy."""
    def fn(symbols: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(symbols.astype(np.float32)).to(device).unsqueeze(0)
        y = attack(channel(x))
        return y.detach().reshape(-1).cpu().double().numpy()   # MPS has no float64
    return fn


def _high_bits_lost(lost: np.ndarray, quant_bits: int) -> bool:
    """True if any lost bit is in the high half of a value (bits LSB first)."""
    per_value = lost.reshape(-1, quant_bits)
    return bool(per_value[:, quant_bits // 2:].any())


# ═════════════════════════════════════════════════════════════════════════════
# Reports / statistics
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class PacketReportR:
    """Outcome of one image.

    status: ``ok`` (everything verified, no attack seen) | ``repaired`` (attack
    seen, everything still verified) | ``partial`` (some chunks unverified or
    erased) | ``link_down`` (handshake / header never verified: zero latent)
    """
    status: str
    accepted: bool            # latent was passed on to the generator
    tampered: bool            # junk, deletion, failed MAC or overflow detected
    chunk_loss: float = 0.0   # fraction of chunks that never verified
    important_ok: bool = False  # high half of every value verified
    round_trips: int = 0
    bit_errors: int = -1      # raw BPSK errors (simulation-only, -1 = n/a)
    bits_compared: int = 0
    channel_uses: int = 0     # BPSK symbols, both directions

    def __str__(self) -> str:
        errs = "n/a" if self.bit_errors < 0 else f"{self.bit_errors}/{self.bits_compared}"
        return (f"status={self.status} accepted={self.accepted} tampered={self.tampered} "
                f"chunk_loss={self.chunk_loss:.4f} important_ok={self.important_ok} "
                f"round_trips={self.round_trips} bit_errors={errs}")


class LinkStatsR:
    """Running counters over the images sent through a Cifrar-R link."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.packets = 0
        self.accepted = 0
        self.tampered = 0
        self.important_ok = 0
        self.chunk_loss = 0.0
        self.round_trips = 0
        self.bit_errors = 0
        self.bits_compared = 0
        self.channel_uses = 0

    def update(self, rep: PacketReportR) -> None:
        self.packets += 1
        self.accepted += int(rep.accepted)
        self.tampered += int(rep.tampered)
        self.important_ok += int(rep.important_ok)
        self.chunk_loss += rep.chunk_loss
        self.round_trips += rep.round_trips
        self.channel_uses += rep.channel_uses
        if rep.bit_errors >= 0:
            self.bit_errors += rep.bit_errors
            self.bits_compared += rep.bits_compared

    def summary(self) -> Dict[str, float]:
        n = max(self.packets, 1)
        return {
            "packets":      self.packets,
            "accepted":     self.accepted,
            "reject_rate":  (self.packets - self.accepted) / n,
            "tamper_rate":  self.tampered / n,
            "link_ber":     self.bit_errors / max(self.bits_compared, 1),
            "channel_uses": self.channel_uses / n,      # per image
            "chunk_loss":   self.chunk_loss / n,
            "important_ok": self.important_ok / n,
            "round_trips":  self.round_trips / n,
        }

    def __str__(self) -> str:
        s = self.summary()
        return (f"packets={s['packets']} accepted={s['accepted']} "
                f"reject_rate={s['reject_rate']:.3f} tamper_rate={s['tamper_rate']:.3f} "
                f"important_ok={s['important_ok']:.3f} chunk_loss={s['chunk_loss']:.4f} "
                f"link_BER={s['link_ber']:.3e} round_trips={s['round_trips']:.1f} "
                f"channel_uses/image={s['channel_uses']:.0f}")


# ═════════════════════════════════════════════════════════════════════════════
# End-to-end link  (the only object the pipeline talks to)
# ═════════════════════════════════════════════════════════════════════════════

class CifrarRLatentLink:
    """TX -> channel -> attack -> RX with Cifrar-R, one transmission per image.

    Parameters
    ----------
    seed : int
        Shared secret.
    quant_bits : int
        8 or 16.
    scheme : str
        ``"cifrar_r"`` (one-way) or ``"cifrar_r_arq"`` (handshake + ARQ).
    fec, fec_n : str, int
        ``"repetition"`` (n odd), ``"hamming"`` or ``"none"``.
    max_rounds : int
        ARQ / handshake retry cap before the link reports ``link_down``.
    erase_factor : float
        Symbols stronger than this × the median amplitude (or exactly zero)
        are treated as erasures.  0 disables.
    keep_unverified : bool
        Use in-sync chunks that failed the MAC as a flagged best guess
        (True) or erase them (False).
    """

    def __init__(self, seed: int = 42, quant_bits: int = 8, scheme: str = "cifrar_r_arq",
                 fec: str = "repetition", fec_n: int = 5, max_rounds: int = 6,
                 max_skip: int = 4096, erase_factor: float = 3.0,
                 keep_unverified: bool = True):
        if scheme not in SCHEMES:
            raise ValueError(f"scheme must be one of {SCHEMES}")
        self.seed = seed
        self.quantizer = LatentQuantizer(quant_bits)
        self.scheme = scheme
        self.fec_type, self.fec_n = fec, fec_n
        self.fec = build_fec(fec, fec_n)
        self.max_rounds = max_rounds
        self.max_skip = max_skip
        self.erase_factor = erase_factor
        self.keep_unverified = keep_unverified
        self.reverse_attack: Optional[nn.Module] = None   # RX -> TX attacker (ARQ)
        self.stats = LinkStatsR()
        self._frame = 0
        self._rng = np.random.default_rng()

    def reset_stats(self) -> None:
        self.stats.reset()

    @torch.no_grad()
    def __call__(self, latent: torch.Tensor, channel: nn.Module,
                 attack: nn.Module) -> Tuple[torch.Tensor, List[PacketReportR]]:
        """Send every sample in ``latent`` (B, ...) through the link.

        Returns the received latent (same shape/dtype/device) and one
        :class:`PacketReportR` per sample.
        """
        received, reports = [], []
        for sample in latent:
            rec, rep = self._send_one(sample, channel, attack)
            self.stats.update(rep)
            received.append(rec)
            reports.append(rep)
        return torch.stack(received).to(latent.dtype), reports

    def _send_one(self, sample: torch.Tensor, channel: nn.Module, attack: nn.Module):
        device, shape = sample.device, sample.shape
        bits = self.quantizer.bits
        raw, lo, hi = self.quantizer.quantise(sample)
        erasure = torch.zeros(tuple(shape), dtype=torch.float32, device=device)
        fwd = LinkDirection(_torch_channel(channel, attack, device), self.fec, self.erase_factor)

        if self.scheme == "cifrar_r":
            # Frame counter doubles as the nonce; both ends keep it in step
            self._frame += 1
            rx_raw, rx_lo, rx_hi, res, lost = send_oneway(
                raw, lo, hi, bits, self.seed, self._frame, fwd,
                self.max_skip, self.keep_unverified)
            n_chunks = len(res.chunk_ok)
            rep = PacketReportR(
                status="", accepted=rx_raw is not None, tampered=bool(res.tampered),
                chunk_loss=res.chunks_lost / max(n_chunks, 1),
                important_ok=rx_raw is not None and not _high_bits_lost(
                    lost_bits_verified(res, ONEWAY_HEADER_BYTES * 8), bits),
                channel_uses=fwd.symbols_sent)
            rounds = 0
        else:
            rev_attack = self.reverse_attack if self.reverse_attack is not None else nn.Identity()
            rev = LinkDirection(_torch_channel(channel, rev_attack, device), self.fec, self.erase_factor)
            link = SecureLink(self.seed, fwd, rev, self.max_rounds, self.max_skip,
                              self._rng, self.keep_unverified)
            rx_raw, rx_lo, rx_hi = link.transmit(raw, lo, hi, bits)
            s = link.stats
            total = max(s["high_chunks"] + s["low_chunks"], 1)
            rep = PacketReportR(
                status="", accepted=rx_raw is not None, tampered=bool(s["tampered"]),
                chunk_loss=(s["high_lost"] + s["low_lost"]) / total if rx_raw is not None else 1.0,
                important_ok=rx_raw is not None and s["high_lost"] == 0,
                channel_uses=s["fwd_symbols"] + s["rev_symbols"])
            rounds = s["round_trips"]
            fwd.bit_errors += rev.bit_errors
            fwd.bits_compared += rev.bits_compared

        rep.round_trips = rounds
        if fwd.bits_compared:
            rep.bit_errors, rep.bits_compared = fwd.bit_errors, fwd.bits_compared
        if not rep.accepted:
            rep.status = "link_down"
            return erasure, rep
        rep.status = ("partial" if rep.chunk_loss > 0 else
                      "repaired" if rep.tampered else "ok")
        return self.quantizer.dequantise(rx_raw, rx_lo, rx_hi, shape, device), rep

    def __repr__(self) -> str:  # the seed is a secret, so it is not printed
        fec = f"{self.fec_type}({self.fec_n})" if self.fec_type == "repetition" else self.fec_type
        return (f"CifrarRLatentLink(cipher=Cifrar-R, scheme='{self.scheme}', fec={fec}, "
                f"modulation=BPSK, quant_bits={self.quantizer.bits}, "
                f"max_rounds={self.max_rounds}, erase_factor={self.erase_factor}, "
                f"keep_unverified={self.keep_unverified})")


def lost_bits_verified(res, skip_bits: int) -> np.ndarray:
    """Per-bit mask of latent bits whose chunk did not verify (header bits skipped)."""
    n_bits = len(res.plaintext) * 8
    ok = np.repeat(np.asarray(res.chunk_ok, dtype=bool), CHUNK_BITS)[:n_bits]
    return ~ok[skip_bits:]

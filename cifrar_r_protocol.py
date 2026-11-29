"""
cifrar_r_protocol.py — Cifrar-R transmission schemes (flood-resistant Cifrar)

Same protocol as protocol.py in the Semantic-Communication-Pipeline repo
(Enc3-R there, Cifrar-R here), adapted to the GAN-SeCom link:

  "cifrar_r"      One-way.  [header | latent bytes] is Cifrar-R encrypted;
                  the receiver re-synchronises on the keyed padding after
                  flooded or deleted bits and treats chunks it cannot verify
                  as erasures.

  "cifrar_r_arq"  Two-way, importance-aware.

        TX                                               RX
        │── HELLO {Ns} ─────────────────────────────────▶│  1. handshake
        │◀─────────────────────────── HELLO-ACK {Nr} ────│     session = H_k(Ns‖Nr)
        │── HEADER (min / max) ─────────────────────────▶│  2. tier 0, acknowledged
        │◀───────────────────────────────────── ACK ─────│
        │── HIGH half of every value ───────────────────▶│  3. tier 1, acknowledged
        │◀──────────── ACK bitmap {chunks that verified} │
        │── only the missing chunks ────────────────────▶│     ≤ max_rounds rounds
        │── LOW half of every value ────────────────────▶│  4. tier 2, best effort

  Every message, including HELLO-ACK and the ACK bitmaps, is a Cifrar-R
  frame: keyed MAC bound to the session, message type and round, so
  acknowledgements cannot be forged or replayed and junk around them is
  skipped.  Hitting max_rounds means the link is under sustained attack;
  it is reported (link_down) instead of delivering corrupted data.

Chunks that failed the MAC but stayed in sync (typically a few noisy bits)
are used as an unverified best guess when keep_unverified=True (the frame is
still flagged as tampered), or erased when False.  Erased bits are filled
with the midpoint of their value's remaining range.  The header (min / max)
is only ever used verified.
"""

import struct
from typing import Callable, Optional, Tuple

import numpy as np

import cifrar_r
from fec import RepetitionCode, HammingCode74, bpsk_modulate, bpsk_demodulate_erasure


CHUNK_BITS = 26   # Cifrar / Cifrar-R data bits per chunk

# Cifrar-R stream ids — keep MACs and padding of different messages apart
STREAM_DATA      = 1
STREAM_HELLO     = 2
STREAM_HELLO_ACK = 3
STREAM_HEADER    = 4
STREAM_HIGH      = 5
STREAM_LOW       = 6

HEADER_BYTES = 8  # float32 lo, float32 hi

# One-way frames carry the header 3 times, each copy padded to whole chunks
# (13 bytes = 4 chunks) so the copies fail independently: without a verified
# header the receiver cannot dequantise anything.
HEADER_COPIES      = 3
HEADER_COPY_BYTES  = 13
ONEWAY_HEADER_BYTES = HEADER_COPIES * HEADER_COPY_BYTES


def _ack_stream(stream: int, rnd: int) -> int:
    return (stream << 16) | 0x8000 | rnd


# =====================================================================
#  Bit helpers (Cifrar bit order: LSB first within each byte)
# =====================================================================

def bytes_to_bits(data: bytes, n_bits: int) -> np.ndarray:
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")[:n_bits]


def bits_to_bytes(bits: np.ndarray) -> bytes:
    return np.packbits(bits.astype(np.uint8), bitorder="little").tobytes()


def lost_bit_mask(chunk_ok, n_bits: int) -> np.ndarray:
    """Per-bit mask of the chunks that did not arrive (chunk_ok covers all chunks)."""
    ok = np.repeat(np.asarray(chunk_ok, dtype=bool), CHUNK_BITS)[:n_bits]
    return ~ok


def usable_chunks(res, keep_unverified: bool) -> np.ndarray:
    """Verified chunks, plus in-sync unverified ones if keep_unverified."""
    ok = np.array(res.chunk_ok, dtype=bool)
    if keep_unverified:
        ok |= np.array(res.chunk_synced, dtype=bool)
    return ok


def midpoint_fill(bits: np.ndarray, lost: np.ndarray, width: int,
                  msb_first: bool = True) -> np.ndarray:
    """
    Replace lost bits so each affected `width`-bit value lands in the middle
    of the range still consistent with its received bits: the most
    significant lost bit becomes 1, the other lost bits 0.
    """
    out = bits.copy()
    idx = np.flatnonzero(lost)
    if idx.size == 0:
        return out

    pos   = idx % width
    sig   = (width - 1 - pos) if msb_first else pos
    value = idx // width

    out[idx] = 0
    order = np.lexsort((-sig, value))
    first = np.r_[True, value[order][1:] != value[order][:-1]]
    out[idx[order][first]] = 1
    return out


# =====================================================================
#  Importance split + header
# =====================================================================

def _value_dtype(bits: int):
    return np.uint8 if bits == 8 else np.dtype("<u2")


def split_bitplanes(raw_bytes: bytes, bits: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split every quantised value into its high and low halves.

    A wrong bit k shifts a value by 2^k levels, i.e. 4^k in squared error,
    so the high half carries ~99.6 % of the damage a corrupted 8-bit value
    can cause.  The link protects it more strongly than the low half.

    Returns:
        high, low : uint8 arrays of 0/1 bits, value by value, MSB first.
    """
    q = np.frombuffer(raw_bytes, dtype=_value_dtype(bits))
    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint32)
    planes = ((q.astype(np.uint32)[:, None] >> shifts) & 1).astype(np.uint8)
    half = bits // 2
    return planes[:, :half].flatten(), planes[:, half:].flatten()


def merge_bitplanes(high: np.ndarray, low: np.ndarray, bits: int = 8) -> bytes:
    """Inverse of split_bitplanes()."""
    half = bits // 2
    planes = np.concatenate(
        [high.reshape(-1, half), low.reshape(-1, half)], axis=1
    ).astype(np.uint32)
    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint32)
    q = (planes << shifts).sum(axis=1)
    return q.astype(_value_dtype(bits)).tobytes()


def pack_header(lo: float, hi: float) -> bytes:
    """min / max of the latent as float32 — lossless, the quantiser works in float32."""
    return struct.pack("<ff", lo, hi)


def unpack_header(header: bytes) -> Tuple[float, float]:
    return struct.unpack("<ff", header[:HEADER_BYTES])


# =====================================================================
#  One direction of the physical link
# =====================================================================

class LinkDirection:
    """
    FEC encode → BPSK → channel (+ attacker) → erasure-aware BPSK demod.

    With a repetition code the coded bits are handed to Cifrar-R unmerged
    (rep = n): it does the majority vote itself, so it can re-synchronise
    even when the attacker inserts a number of symbols that is not a
    multiple of n.  Hamming is decoded here with block-phase tracking,
    so inserted symbols do not garble the rest of the stream (rep = 1).

    Args:
        channel_fn   : numpy symbols → received numpy symbols (channel + attack).
        fec          : RepetitionCode, HammingCode74 or None.
        erase_factor : see fec.bpsk_demodulate_erasure (<= 0 disables).
    """

    def __init__(self, channel_fn: Callable, fec=None, erase_factor: float = 3.0):
        self.channel_fn    = channel_fn
        self.fec           = fec
        self.erase_factor  = erase_factor
        self.symbols_sent  = 0
        self.bit_errors    = 0     # raw BPSK errors, counted when no symbols were
        self.bits_compared = 0     # inserted or deleted (simulation-only)

    def send(self, bits: np.ndarray) -> Tuple[np.ndarray, int]:
        coded   = self.fec.encode(bits) if self.fec is not None else bits
        symbols = bpsk_modulate(coded)
        self.symbols_sent += len(symbols)

        rx = self.channel_fn(symbols)
        rx_bits = bpsk_demodulate_erasure(rx, self.erase_factor)
        if len(rx) == len(symbols):
            self.bit_errors    += int(((rx < 0) != (symbols < 0)).sum())
            self.bits_compared += len(symbols)

        if isinstance(self.fec, RepetitionCode):
            return rx_bits, self.fec.n
        hard = np.where(rx_bits == 2, 0, rx_bits)     # block codes cannot use erasures
        if isinstance(self.fec, HammingCode74):
            return self.fec.decode_hard_resync(hard), 1
        if self.fec is not None:
            return self.fec.decode_hard(hard), 1
        return rx_bits, 1


# =====================================================================
#  One-way Cifrar-R  ("cifrar_r")
# =====================================================================

def send_oneway(raw_bytes: bytes, lo: float, hi: float, quant_bits: int,
                key_seed: int, nonce: int, link: LinkDirection,
                max_skip: int = 4096, keep_unverified: bool = True):
    """
    Encrypt [header × 3 | latent bytes] → link → resync + decrypt.  `nonce`
    is a frame counter both ends keep in step.

    Returns (raw_bytes, lo, hi, result, payload_lost) as seen by the
    receiver; raw_bytes is None if no header copy verified.  payload_lost
    is the per-bit mask of latent bits that were filled in.
    """
    copy  = pack_header(lo, hi).ljust(HEADER_COPY_BYTES, b"\0")
    frame = copy * HEADER_COPIES + raw_bytes
    n_bits = len(frame) * 8
    tx  = cifrar_r.encrypt(frame, key_seed, nonce, STREAM_DATA)
    rx, rep = link.send(tx)
    res = cifrar_r.decrypt(rx, key_seed, nonce, STREAM_DATA, n_bits,
                           rep=rep, max_skip=max_skip)

    # First header copy whose chunks all verified; never dequantise with an
    # unverified min / max
    per_copy = HEADER_COPY_BYTES * 8 // CHUNK_BITS
    rx_lo = rx_hi = None
    for i in range(HEADER_COPIES):
        if all(res.chunk_ok[i * per_copy:(i + 1) * per_copy]):
            rx_lo, rx_hi = unpack_header(res.plaintext[i * HEADER_COPY_BYTES:])
            break
    if rx_lo is None:
        return None, None, None, res, None
    hdr_bits = ONEWAY_HEADER_BYTES * 8

    bits = bytes_to_bits(res.plaintext, n_bits)[hdr_bits:]
    lost = lost_bit_mask(usable_chunks(res, keep_unverified), n_bits)[hdr_bits:]
    bits = midpoint_fill(bits, lost, quant_bits, msb_first=False)
    return bits_to_bytes(bits), rx_lo, rx_hi, res, lost


# =====================================================================
#  Handshake + importance-aware ARQ  ("cifrar_r_arq")
# =====================================================================

class SecureLink:
    """
    Sender and receiver of the importance-aware protocol, simulated end to end.

    Args:
        key_seed   : Shared secret.
        forward    : LinkDirection TX → RX.
        reverse    : LinkDirection RX → TX (handshake reply, ACKs).
        max_rounds : Retry cap for the handshake and for each acknowledged tier.
        max_skip   : Junk Cifrar-R bits the receiver searches past per chunk.
        rng        : numpy Generator used for the handshake nonces.
        keep_unverified : Use in-sync chunks that never verified as a best
                     guess (True) or erase them (False).
    """

    def __init__(
        self,
        key_seed:   int,
        forward:    LinkDirection,
        reverse:    LinkDirection,
        max_rounds: int = 6,
        max_skip:   int = 4096,
        rng:        Optional[np.random.Generator] = None,
        keep_unverified: bool = True,
    ):
        self.key_seed   = key_seed
        self.forward    = forward
        self.reverse    = reverse
        self.max_rounds = max_rounds
        self.max_skip   = max_skip
        self.rng        = rng or np.random.default_rng()
        self.keep_unverified = keep_unverified
        self.stats      = self._new_stats()

    @staticmethod
    def _new_stats() -> dict:
        return {
            "round_trips":  0,
            "handshake_ok": False,
            "header_ok":    False,
            "high_chunks":  0,
            "low_chunks":   0,
            "high_lost":    0,      # tier-1 chunks never verified after ARQ
            "low_lost":     0,      # tier-2 chunks not verified (best effort)
            "unverified":   0,      # of those, used as a best guess
            "skipped_bits": 0,      # junk the receivers resynchronised past
            "tampered":     False,  # any frame showed junk, loss or deletion
            "link_down":    False,  # retry cap hit — sustained attack
            "fwd_symbols":  0,
            "rev_symbols":  0,
        }

    def _nonce(self) -> int:
        return int(self.rng.integers(0, 2**64, dtype=np.uint64))

    def _xfer(self, direction: LinkDirection, data: bytes, nonce: int,
              stream: int, chunk_ids=()):
        """Cifrar-R frame over one direction; returns the receiver's DecryptResult."""
        n_bits = len(data) * 8
        tx = cifrar_r.encrypt(data, self.key_seed, nonce, stream, list(chunk_ids))
        rx, rep = direction.send(tx)
        res = cifrar_r.decrypt(rx, self.key_seed, nonce, stream, n_bits,
                               list(chunk_ids), rep=rep, max_skip=self.max_skip)
        self.stats["skipped_bits"] += res.skipped_bits
        self.stats["tampered"]     |= res.tampered
        return res

    # ── 1. handshake ─────────────────────────

    def handshake(self) -> Optional[int]:
        """Agree on a fresh session nonce. None if no attempt got through."""
        for _ in range(self.max_rounds):
            self.stats["round_trips"] += 1

            ns = self._nonce()
            hello = self._xfer(self.forward, struct.pack("<Q", ns), 0, STREAM_HELLO)
            if not all(hello.chunk_ok):
                continue        # RX heard nothing valid → TX times out, retries

            # Reply is bound to Ns by its MAC, so an old reply cannot be replayed
            nr = self._nonce()
            reply = self._xfer(self.reverse, struct.pack("<Q", nr), ns, STREAM_HELLO_ACK)
            if not all(reply.chunk_ok):
                continue

            nr_rx = struct.unpack("<Q", reply.plaintext[:8])[0]
            self.stats["handshake_ok"] = True
            return cifrar_r.keyed_hash(self.key_seed, struct.pack("<QQ", ns, nr_rx))
        return None

    # ── 2/3. acknowledged delivery ───────────

    def send_acked(self, data: bytes, session: int, stream: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Selective-repeat ARQ: send every chunk; RX answers with an authenticated
        bitmap of the chunks it holds; TX resends only the missing ones.

        Returns the receiver's bits, its per-chunk verified flags, and its
        per-chunk usable flags (verified, or an in-sync best guess).
        """
        n_bits   = len(data) * 8
        n_chunks = -(-n_bits // CHUNK_BITS)
        rx_bits  = np.zeros(n_bits, dtype=np.uint8)
        rx_ok    = np.zeros(n_chunks, dtype=bool)
        rx_guess = np.zeros(n_chunks, dtype=bool)
        pending  = list(range(n_chunks))

        for rnd in range(self.max_rounds):
            self.stats["round_trips"] += 1

            res = self._xfer(self.forward, data, session, stream, pending)
            got = bytes_to_bits(res.plaintext, n_bits)
            for ok, synced, c in zip(res.chunk_ok, res.chunk_synced, pending):
                span = slice(c * CHUNK_BITS, (c + 1) * CHUNK_BITS)
                if rx_ok[c]:
                    continue        # already verified (resent because an ACK was lost)
                if ok:
                    rx_ok[c] = True
                    rx_bits[span] = got[span]
                elif synced and not rx_guess[c]:
                    rx_guess[c] = True
                    rx_bits[span] = got[span]

            bitmap = bits_to_bytes(rx_ok)
            ack = self._xfer(self.reverse, bitmap, session, _ack_stream(stream, rnd))
            if all(ack.chunk_ok):
                acked   = bytes_to_bits(ack.plaintext, n_chunks).astype(bool)
                pending = [c for c in range(n_chunks) if not acked[c]]
            # else: ACK lost or forged — TX resends everything still pending

            if not pending:
                break

        usable = rx_ok | (rx_guess if self.keep_unverified else False)
        return rx_bits, rx_ok, usable

    # ── 4. best effort ───────────────────────

    def send_once(self, data: bytes, session: int, stream: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        res = self._xfer(self.forward, data, session, stream)
        return (bytes_to_bits(res.plaintext, len(data) * 8),
                np.array(res.chunk_ok, dtype=bool),
                usable_chunks(res, self.keep_unverified))

    # ── full transmission ────────────────────

    def transmit(self, raw_bytes: bytes, lo: float, hi: float, quant_bits: int):
        """
        Send one quantised latent.

        Returns (raw_bytes, lo, hi) as reconstructed by the receiver, or
        (None, None, None) if the handshake or header never got through.
        """
        self.stats = self._new_stats()
        fwd0, rev0 = self.forward.symbols_sent, self.reverse.symbols_sent
        result = self._transmit(raw_bytes, lo, hi, quant_bits)
        self.stats["fwd_symbols"] = self.forward.symbols_sent - fwd0
        self.stats["rev_symbols"] = self.reverse.symbols_sent - rev0
        return result

    def _transmit(self, raw_bytes: bytes, lo: float, hi: float, bits: int):
        session = self.handshake()
        if session is None:
            self.stats["link_down"] = True
            return None, None, None

        hdr_bits, hdr_ok, _ = self.send_acked(pack_header(lo, hi), session, STREAM_HEADER)
        if not hdr_ok.all():       # never dequantise with an unverified min / max
            self.stats["link_down"] = True
            return None, None, None
        self.stats["header_ok"] = True
        rx_lo, rx_hi = unpack_header(bits_to_bytes(hdr_bits))

        high, low = split_bitplanes(raw_bytes, bits)

        high_rx, high_ok, high_use = self.send_acked(bits_to_bytes(high), session, STREAM_HIGH)
        low_rx,  low_ok,  low_use  = self.send_once(bits_to_bytes(low), session, STREAM_LOW)
        self.stats["high_chunks"] = len(high_ok)
        self.stats["low_chunks"]  = len(low_ok)
        self.stats["high_lost"]   = int((~high_ok).sum())
        self.stats["low_lost"]    = int((~low_ok).sum())
        self.stats["unverified"]  = int((high_use & ~high_ok).sum() + (low_use & ~low_ok).sum())

        high_rx = midpoint_fill(high_rx[:len(high)], lost_bit_mask(high_use, len(high)), bits // 2)
        low_rx  = midpoint_fill(low_rx[:len(low)],   lost_bit_mask(low_use,  len(low)),  bits // 2)
        return merge_bitplanes(high_rx, low_rx, bits), rx_lo, rx_hi

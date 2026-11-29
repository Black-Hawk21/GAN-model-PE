# Cifrar-R — flood-resistant Cifrar

Cifrar-R is the flood-resistant version of Cifrar (Enc3). It is the same
algorithm as Enc3-R in the Semantic-Communication-Pipeline project, packaged
for this GAN pipeline as the `cifrar_r` Python module (`cifrar_r.cpp`).

## Why Cifrar needed a new version

| Weak spot in Cifrar | Effect |
|---|---|
| Chunks are found at fixed positions | One inserted (flooded) or deleted bit shifts every later chunk → whole image lost |
| The `x` field is outside the MAC | Flipping it corrupts data with `tampered = false` |
| `simple_hash` has no key | An attacker can change data and recompute the MAC |
| Same padding in every frame | Frames can be compared and replayed (the sequence-number check only stops naive replay) |
| No error correction | Any single bit error rejects the image (0 % → 100 % rejection between 15 and 13 dB) |

## What Cifrar-R does

Same scrambling (XOR → rotate → swap → reverse) and the same 1-to-X noise
padding, so a chunk has the same length (~292 bits for 26 data bits). Then:

1. **Keyed noise as a map.** `x` and every padding bit come from
   `SipHash(key, frame #, message type, chunk #)`. The receiver can make
   exactly the same noise bits, so ~90 % of the stream is known to it. It
   tracks the stream group by group; when the known noise stops matching
   (junk inserted, bits deleted) it slides until it matches again and keeps
   reading. Inserted bits only shift the stream — the data is recovered.
2. **Keyed seal.** 32-bit SipHash-2-4 MAC over frame #, message type, chunk #
   and data. Seal bits are mixed between the data bits.
3. **Fresh every frame.** Changing the frame number changes all padding: no
   frame alignment for an eavesdropper, no replay.
4. **Error correction underneath.** Repetition-5 by default (`--fec`), decoded
   by Cifrar-R itself so it can resync on the coded bits.
5. **Erasures (new in this repo).** The receiver marks symbols that cannot
   come from the sender — far stronger than the median amplitude
   (`--flood_value` flooding) or exactly zero (`eavesdrop_null`) — as erased
   and ignores them in the majority vote. A uniform gain (pilot spoofing,
   fading) does not trigger it.
6. **Bounded receiver.** Receive buffer ≤ 4× the expected size and a limited
   search effort, so a flood storm cannot stall it.

## Schemes (`--cipher`)

* `cifrar` — original Cifrar (unchanged, default).
* `cifrar_r` — one-way Cifrar-R: `[header × 3 | latent]` in one frame.
  Chunks that cannot be verified become erasures (filled with the middle of
  their value range). Needs no return channel.
* `cifrar_r_arq` — Cifrar-R + handshake + importance-aware ARQ:

```
 TX                                               RX
 │── HELLO {Ns} ─────────────────────────────────▶│  1. handshake → fresh session
 │◀─────────────────────────── HELLO-ACK {Nr} ────│
 │── HEADER (min / max) ─────────────────────────▶│  2. must arrive, else link_down
 │◀───────────────────────────────────── ACK ─────│
 │── HIGH 4 bits of every value ─────────────────▶│  3. re-sent until acknowledged
 │◀──────────── ACK bitmap {chunks that verified} │     (max --max_rounds)
 │── LOW 4 bits of every value ──────────────────▶│  4. best effort
```

A wrong top bit moves a value a lot, a wrong bottom bit hardly matters: the
top 4 bits carry 99.6 % of the possible error, so only they are re-sent.
Every message, including the ACKs, is a Cifrar-R frame bound to the session,
so ACKs cannot be faked or replayed. The attacker hits both directions.

## Reports

Per image (`PacketReportR`): `status` = `ok` | `repaired` (attack seen, all
verified) | `partial` (some chunks unverified / erased) | `link_down`
(nothing trustworthy arrived → all-zero latent), plus `important_ok`,
`chunk_loss`, `round_trips`, `bit_errors`, `channel_uses`.

`link.stats.summary()`: `reject_rate`, `tamper_rate`, `important_ok`,
`chunk_loss`, `round_trips`, `link_ber`, `channel_uses` (per image).

## Cost

| | Cifrar | Cifrar-R | Cifrar-R + ARQ |
|---|---|---|---|
| BPSK symbols per image (clean, 15 dB) | 1.3 M | 6.5 M | 6.6 M (more when re-sending) |
| Link CPU time per image | ~4 s (pure Python) | ~0.2 s | ~0.2 s (up to ~1.4 s under attack) |
| Return channel | no | no | yes |

The extra symbols are the repetition-5 error correction (`--fec_n 3` uses
~3.9 M); without it Cifrar-R would have Cifrar's size.

## Limitations

- The key is still the 32-bit `--cipher_seed`; a strong attacker could brute-force it offline.
- One-way `cifrar_r` cannot re-send: bursts very close together, or heavy
  overwrite / nulling, still cost some chunks (filled values). `cifrar_r_arq`
  re-sends the important ones.
- Jamming (`--attack_power 10`) and `interleave` destroy the signal itself:
  every scheme loses the image; Cifrar-R reports it (`link_down`) instead of
  passing garbage on.

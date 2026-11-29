
# Channel-aware GAN Inversion for Semantic Communication — with Cifrar-R

This repository contains the implementation of a channel-aware GAN inversion method designed to extract meaningful semantic information from original inputs and map it into a channel-correlated latent space, which can eliminates the necessity for additional channel encoder and decoder.

This copy adds **Cifrar-R**, the flood-resistant version of the Cifrar cipher,
and an importance-aware handshake (ARQ) for sending the latent securely.
What it is: [CIFRAR_R.md](CIFRAR_R.md). Which files changed: [CHANGES.md](CHANGES.md).
The original Cifrar is still available and is the default.

**Guides in [`docs/`](docs/):**

| File | What's in it |
|---|---|
| [`docs/How_to_Run.pdf`](docs/How_to_Run.pdf) / [`docs/HOW_TO_RUN.md`](docs/HOW_TO_RUN.md) | Setup, every command, where results go, how to read the logs, troubleshooting |
| [`docs/Cifrar-R_Explained.pdf`](docs/Cifrar-R_Explained.pdf) | How the encryption works, in simple English with diagrams, plus results |

## How the pipeline works

```
image ──▶ GAN inversion (optimise a 28×512 W+ latent through the analog channel)
      ──▶ secure link:  quantise → cipher → FEC → BPSK → AWGN → attack → decode → verify
      ──▶ SemanticStyleGAN generator ──▶ reconstructed image  (PSNR / MS-SSIM / LPIPS)
```

The cipher is not differentiable, so the latent optimisation still uses the
analog channel; only the final transmission goes through the secure link.

## 1. Setup (once)

Requirements: Python 3.9+ and a C++ compiler (`xcode-select --install` on
macOS, `build-essential` on Linux). A GPU is optional — CUDA and Apple-silicon
(MPS) are used automatically, otherwise the CPU.

**One command:**

```bash
cd GAN-model-PE-Enc3R
./setup.sh
```

It creates `.venv`, installs `requirements.txt`, builds the Cifrar-R module,
downloads the pretrained checkpoint (374 MB) into `pretrained/` and runs the
self-test. **Or step by step:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./build_cifrar_r.sh
wget https://github.com/seasonSH/SemanticStyleGAN/releases/download/1.0.0/CelebAMask-HQ-512x512.pt \
     -O pretrained/CelebAMask-HQ-512x512.pt      # or: curl -L -o pretrained/... <url>
python test_cifrar_r.py                           # should end with "all checks passed"
```

The first run of `main.py` / `evaluate.py` also downloads the VGG16 weights
used by the LPIPS loss (~530 MB, cached in `~/.cache/torch`).

Every new terminal: `source .venv/bin/activate` inside this folder.

## 2. How to run

### Image transmission (`main.py`)

```bash
# no encryption (analog latent), as in the original repo
python main.py --ckpt pretrained/CelebAMask-HQ-512x512.pt --dataset ./data/examples --snr_db 15

# original Cifrar
python main.py --snr_db 15 --encrypt true --cipher cifrar

# Cifrar-R, one-way
python main.py --snr_db 15 --encrypt true --cipher cifrar_r

# Cifrar-R + handshake / ARQ (recommended)
python main.py --snr_db 15 --encrypt true --cipher cifrar_r_arq

# ... under an attack, e.g. bit flooding by insertion or this repo's overwrite flooding
python main.py --snr_db 15 --encrypt true --cipher cifrar_r_arq --attack bit_insertion
python main.py --snr_db 15 --encrypt true --cipher cifrar_r_arq --attack bit_flooding
```

Reconstructed images go to `results/inversion/<snr>dB/<attack>_<cipher>/recon/`;
the log with Avg PSNR / MS-SSIM / LPIPS and the per-image link report goes to
`results/log/`. Defaults: 300 optimisation steps per image, first 100 images
of `--dataset`. For a quick try use `--step 50`.

Speed: on an Apple-silicon Mac (MPS) one image takes ~4 min at 300 steps;
on an 8 GB Mac close other apps first — once the system starts swapping a run
can take 3–5× longer. A CUDA GPU is much faster; CPU-only works but is slow
(~15–20 min per image).

### SNR sweep with plots (`evaluate.py`)

```bash
python evaluate.py --data_dir data/examples --snr_list 5 10 15 20 \
       --encrypt true --cipher cifrar_r_arq --attack bit_insertion
```

Writes `results/eval_<time>_<attack>_<cipher>/`: `metrics.csv`, `metrics.json`,
reconstructed images per SNR and plots (BER, PSNR, SSIM, spectral efficiency,
`security_vs_snr.png`).

### Without the GAN (fast, no checkpoint)

```bash
python test_cifrar_r.py           # Cifrar-R checks + attack table (seconds)
python test_cifrar_r.py --full    # attack table at real latent size (~1 min)
python test_secure_channel.py     # original Cifrar checks
python compare_ciphers.py         # Cifrar vs Cifrar-R vs Cifrar-R + ARQ, every attack (~3 min)
python compare_ciphers.py --snr 10 --save results/compare_10dB.md
```

### Options

| Flag | Default | Meaning |
|------|---------|---------|
| `--encrypt` | `false` | Send the final latent through the secure link |
| `--cipher` | `cifrar` | `cifrar` (original), `cifrar_r` (one-way), `cifrar_r_arq` (handshake + ARQ) |
| `--cipher_seed` | `42` | Shared secret |
| `--quant_bits` | `8` | Latent quantisation (8 or 16 bit) |
| `--fec` / `--fec_n` | `repetition` / `5` | Cifrar-R error correction (`repetition`, `hamming`, `none`) |
| `--max_rounds` | `6` | Cifrar-R ARQ retry cap before reporting `link_down` |
| `--erase_factor` | `3.0` | Cifrar-R: symbols > this × median amplitude, or exactly 0, are erasures (0 = off) |
| `--keep_unverified` | `true` | Cifrar-R: use in-sync chunks that failed the MAC as a flagged guess (`false` = erase) |
| `--on_tamper` / `--replay_check` | `drop` / `strict` | Original Cifrar only (see below) |
| `--device` | `auto` | `cuda`, `mps`, `cpu` or `auto` |
| `--snr_db` | `15` | Channel SNR (`main.py`); `evaluate.py` uses `--snr_list` / `--snr_range` |
| `--step` | `300` | Latent optimisation steps per image |

### Attacks (`--attack`)

| Attack | Options | What it does |
|---|---|---|
| `none` | | — |
| `jamming` | `--attack_power` | Gaussian jammer |
| `bit_flooding` | `--flood_ratio`, `--flood_value` | Overwrites a fraction of symbols with ±value |
| `replay` | `--replay_delay` | Re-sends an earlier transmission |
| `pilot_spoofing` | `--spoof_gain` | Wrong channel gain |
| `fading` | `--fading_type`, `--rician_k` | Rayleigh / Rician fading |
| `eavesdrop_null` | `--null_ratio` | Zeroes a fraction of symbols |
| `interleave` | `--interleave_seed` | Permutes symbols |
| `bit_insertion` | `--burst_len`, `--burst_rate` | **Bit flooding by insertion**: junk bursts inserted into the bit stream (encrypted link only) |
| `bit_deletion` | `--delete_rate` | Symbols removed from the stream (encrypted link only) |
| `targeted_flip` | `--flip_rate`, `--flip_run` | Runs of flipped symbols that beat the FEC (encrypted link only) |

The last three act on the encrypted bit stream; without `--encrypt true` they
have no effect. The attacker also hits the reverse direction of `cifrar_r_arq`.

## 3. Results

Link only, real latent size (28×512), AWGN 15 dB, 3 latents per row
(`python compare_ciphers.py`, full table in `results/compare_ciphers_15dB.md`).
*accepted* = latent reached the generator; *important* = high 4 bits of every
value intact.

| Attack | Cifrar accepted | Cifrar-R accepted / important | Cifrar-R + ARQ accepted / important |
|---|---|---|---|
| none | 100 % | 100 % / 100 % | 100 % / 100 % |
| bit_flooding (30 % overwritten) | **0 %** | 100 % / 0 % | 100 % / **100 %** |
| eavesdrop_null (30 % zeroed) | **0 %** | 100 % / 0 % | 100 % / **100 %** |
| bit_insertion | **0 %** | 100 % / 0 % | 100 % / **100 %** |
| bit_deletion | **0 %** | 100 % / 100 % | 100 % / **100 %** |
| targeted_flip | **0 %** | 100 % / 0 % | 100 % / **100 %** |
| pilot_spoofing, fading | 100 % | 100 % / 100 % | 100 % / 100 % |
| replay | first image only | first image only | first image only |
| jamming, interleave | 0 % | 0 % (reported) | 0 % (`link_down`) |

Cost: ~6.5 M BPSK symbols per image for Cifrar-R (repetition-5 FEC) vs 1.3 M
for Cifrar; link CPU time ~0.2 s per image vs ~4 s for Cifrar.

**End to end with the GAN** (image `data/examples/28161.jpg`, 15 dB, 300 steps, Apple MPS):

| Run | Link result | PSNR |
|---|---|---|
| No encryption, no attack | — | 18.6 dB |
| `bit_insertion` + Cifrar | rejected (`bad_length`) | 6.7 dB |
| `bit_insertion` + Cifrar-R + ARQ | accepted, important bits intact, 5 round trips | **19.2 dB** |
| `bit_flooding`, no encryption | — | 12.9 dB |
| `bit_flooding` + Cifrar | rejected (15 % bit errors) | 6.7 dB |
| `bit_flooding` + Cifrar-R + ARQ | accepted, important bits intact, 9 round trips | **13.1 dB** |

![Cifrar vs Cifrar-R](results/cifrar_r_demo.jpg)

In this repo `bit_flooding` also hits the analog channel during latent
optimisation, so the latent itself is already degraded before it is sent —
Cifrar-R delivers it intact but cannot undo that. A rejected packet becomes an
all-zero latent, which the generator turns into the image shown for Cifrar.
`evaluate.py --snr_list 5 15 --cipher cifrar_r_arq --attack bit_insertion`
reports important bits intact at both 5 dB (raw link BER 3.8 %) and 15 dB.

![Reconstructed Images](results/vis.png)

## Original Cifrar (unchanged)

The original Cifrar (Enc3) bit-level encryption and tamper-detection layer lives in `cifrar.py` (see [CIFRAR.md](CIFRAR.md)); `secure_channel.py` is its call-based bridge.

```
latent -> quantise -> [header: seq, range | payload] -> Cifrar.encrypt -> BPSK
       -> AWGN -> channel attack -> hard decision -> Cifrar.decrypt
       -> integrity / header / replay checks -> dequantise -> generator
```

- `--on_tamper drop` replaces packets that fail the integrity check with an all-zero latent; `keep` decodes them anyway.
- `--replay_check`: `strict` (seq must match the receiver slot), `monotonic`, or `off` (replays pass).
- One image costs about 1.3 M BPSK symbols and about 4 s of CPU time for encrypt + decrypt.
- There is no error-correcting code, so any bit error fails the integrity check. Rejection goes from 0% at 15 dB to 100% at 13 dB.

## Acknowledgments

- This code is based on [SemanticGAN](https://github.com/nv-tlabs/semanticGAN_code) and [SemanticStyleGAN](https://github.com/seasonSH/SemanticStyleGAN/tree/main). We extend our sincere thanks to the authors of these projects for their valuable works.

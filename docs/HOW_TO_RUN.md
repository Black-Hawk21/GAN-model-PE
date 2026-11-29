# How to run the GAN-SeCom project with Cifrar-R

This guide shows, step by step, how to set up and run the GAN model with the
new flood-resistant encryption (Cifrar-R). A nicer printable version with a
diagram is in `How_to_Run.pdf`; how the encryption works is explained in
`Cifrar-R_Explained.pdf` (both in this folder).

---

## 1. What you need

- A Mac or Linux computer with **Python 3.9 or newer**.
- A **C++ compiler** (used once, to build the encryption module):
  - macOS: run `xcode-select --install`
  - Linux: `sudo apt install build-essential`
- About **2 GB of free disk space** (model checkpoint + LPIPS weights).
- A GPU is optional. The code picks the fastest device it finds:
  NVIDIA GPU (CUDA) → Apple-silicon GPU (MPS) → CPU.

---

## 2. Setup (only once)

Open a terminal in the project folder:

```bash
cd GAN-model-PE-Enc3R
./setup.sh
```

`setup.sh` does five things:

1. creates a Python environment in `.venv`
2. installs everything in `requirements.txt`
3. builds the Cifrar-R module (`./build_cifrar_r.sh`)
4. downloads the pretrained GAN checkpoint (374 MB) into `pretrained/`
5. runs the self-test — it must end with **`all checks passed`**

**Doing it by hand instead:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./build_cifrar_r.sh
curl -L -o pretrained/CelebAMask-HQ-512x512.pt \
  https://github.com/seasonSH/SemanticStyleGAN/releases/download/1.0.0/CelebAMask-HQ-512x512.pt
python test_cifrar_r.py
```

---

## 3. Every time you open a new terminal

```bash
cd GAN-model-PE-Enc3R
source .venv/bin/activate
```

---

## 4. Send images through the system (`main.py`)

`main.py` takes the images in `--dataset`, turns each one into a latent with
the GAN, sends the latent over the (attacked) channel and rebuilds the image.

```bash
# 1) no encryption (the original project)
python main.py --snr_db 15

# 2) original Cifrar
python main.py --snr_db 15 --encrypt true --cipher cifrar

# 3) Cifrar-R, one-way (no return channel)
python main.py --snr_db 15 --encrypt true --cipher cifrar_r

# 4) Cifrar-R + handshake / re-send of important bits  (recommended)
python main.py --snr_db 15 --encrypt true --cipher cifrar_r_arq
```

Add an attack with `--attack`, for example:

```bash
python main.py --snr_db 15 --encrypt true --cipher cifrar_r_arq --attack bit_insertion
python main.py --snr_db 15 --encrypt true --cipher cifrar_r_arq --attack bit_flooding
```

For a quick try use fewer optimisation steps: `--step 50` (default 300).
Use your own pictures with `--dataset path/to/folder` (first 100 images are used).

**Where the results go**

| What | Where |
|---|---|
| Rebuilt images | `results/inversion/<snr>dB/<attack>_<cipher>/recon/` |
| Log (Avg PSNR, MS-SSIM, LPIPS, one link report per image) | `results/log/<time>-<snr>db.log` |

**Reading the link report in the log**

Each image gets one line such as
`status=repaired accepted=True tampered=True ... important_ok=True round_trips=5`.

| status | Meaning |
|---|---|
| `ok` | Everything arrived and was verified. No attack seen. |
| `repaired` | An attack was seen (for example junk skipped), but everything was still verified. |
| `partial` | Some pieces could not be verified and were filled with a best guess. Look at `important_ok`. |
| `link_down` | Nothing trustworthy arrived (handshake or header failed). The image is lost (all-zero latent). |

`important_ok=True` means the important (top 4) bits of every latent value
arrived intact. With the original Cifrar the statuses are `ok`, `tampered`,
`replayed`, `bad_header` and `bad_length` (anything but `ok` = image rejected).

---

## 5. Test many SNR values with plots (`evaluate.py`)

```bash
python evaluate.py --data_dir data/examples --snr_list 5 10 15 20 \
       --encrypt true --cipher cifrar_r_arq --attack bit_insertion
```

It creates `results/eval_<time>_<attack>_<cipher>/` with:

- `metrics.csv`, `metrics.json` — PSNR, MS-SSIM, BER, … and for Cifrar-R also
  `important_ok`, `chunk_loss`, `round_trips`, `link_ber`, `channel_uses`
- `psnr_vs_snr.png`, `ssim_vs_snr.png`, `ber_vs_snr.png`,
  `spectral_efficiency_vs_snr.png`, `combined_metrics.png`, `security_vs_snr.png`
- the rebuilt images for every SNR

---

## 6. Quick checks without the GAN (fast, no checkpoint needed)

```bash
python test_cifrar_r.py            # Cifrar-R checks + attack table     (seconds)
python test_cifrar_r.py --full     # same at the real latent size       (~1 min)
python test_secure_channel.py      # original Cifrar checks
python compare_ciphers.py          # Cifrar vs Cifrar-R vs Cifrar-R+ARQ (~3 min)
python compare_ciphers.py --snr 10 --save results/compare_10dB.md
```

---

## 7. Options

| Option | Default | What it does |
|---|---|---|
| `--encrypt` | `false` | Send the final latent through the secure link |
| `--cipher` | `cifrar` | `cifrar` (original), `cifrar_r` (one-way), `cifrar_r_arq` (handshake + re-send) |
| `--cipher_seed` | `42` | The shared secret key |
| `--snr_db` | `15` | Channel quality in dB (`main.py`) |
| `--snr_list` | — | SNR values to test (`evaluate.py`) |
| `--step` | `300` | Optimisation steps per image (fewer = faster, lower quality) |
| `--quant_bits` | `8` | Bits per latent value (8 or 16) |
| `--fec`, `--fec_n` | `repetition`, `5` | Error correction under Cifrar-R (`repetition`, `hamming`, `none`) |
| `--max_rounds` | `6` | How many times the handshake / re-send may try before `link_down` |
| `--erase_factor` | `3.0` | Symbols stronger than 3 × the typical strength, or exactly 0, are ignored (0 = off) |
| `--keep_unverified` | `true` | Use pieces that failed the seal as a flagged best guess (`false` = throw them away) |
| `--device` | `auto` | `cuda`, `mps`, `cpu` or `auto` |
| `--dataset` / `--data_dir` | `./data/examples` | Folder of input images (`main.py` / `evaluate.py`) |

## 8. Attacks (`--attack`)

| Attack | Its options | What the attacker does |
|---|---|---|
| `none` | | nothing |
| `jamming` | `--attack_power` | adds strong noise to everything |
| `bit_flooding` | `--flood_ratio`, `--flood_value` | overwrites 30 % of the symbols with ±5 |
| `eavesdrop_null` | `--null_ratio` | sets 30 % of the symbols to zero |
| `replay` | `--replay_delay` | sends an old transmission again |
| `pilot_spoofing` | `--spoof_gain` | scales the signal by a wrong gain |
| `fading` | `--fading_type`, `--rician_k` | Rayleigh / Rician fading |
| `interleave` | `--interleave_seed` | shuffles the symbols |
| `bit_insertion` | `--burst_len`, `--burst_rate` | **inserts bursts of junk bits** (bit flooding by insertion) |
| `bit_deletion` | `--delete_rate` | removes symbols from the stream |
| `targeted_flip` | `--flip_rate`, `--flip_run` | flips runs of symbols long enough to beat the error correction |

The last three only exist on the encrypted bit stream, so use them with
`--encrypt true`. In `cifrar_r_arq` the attacker also hits the replies
(receiver → sender).

---

## 9. If something goes wrong

| Problem | Fix |
|---|---|
| `No module named 'cifrar_r'` | `source .venv/bin/activate`, then `./build_cifrar_r.sh` |
| `No such file ... CelebAMask-HQ-512x512.pt` | run `./setup.sh` again, or the `curl` line in section 2 |
| First run stops for a while downloading | normal — LPIPS downloads VGG16 weights (~530 MB) once |
| Very slow on a Mac | close other apps (8 GB Macs start swapping); try `--step 50` |
| Warnings like `custom_bwd is deprecated` or `padding of more than 3 dimensions` | harmless |
| `CUDA kernel not built ... using the PyTorch fallback` | still works; install `ninja` + the CUDA toolkit for full speed |
| `--attack bit_insertion` changes nothing | add `--encrypt true` (it only acts on the encrypted stream) |

---

## 10. Which file does what

| File | Role |
|---|---|
| `main.py` | Runs the GAN on a folder of images and sends each latent over the link |
| `evaluate.py` | Same over many SNR values, with CSV + plots |
| `secure_channel_r.py` | The Cifrar-R link used by `main.py` / `evaluate.py` |
| `cifrar_r_protocol.py` | One-way sending and the handshake + re-send protocol |
| `cifrar_r.cpp` → `cifrar_r` module | The Cifrar-R cipher itself (built by `build_cifrar_r.sh`) |
| `fec.py` | Error correction + spotting fake (too strong / zero) symbols |
| `channel_attacks.py` | All the attacks |
| `cifrar.py`, `secure_channel.py` | The original Cifrar and its link (unchanged) |
| `test_cifrar_r.py`, `test_secure_channel.py`, `compare_ciphers.py` | Checks and comparison tables |
| `models/`, `criteria/` | The GAN (SemanticStyleGAN) and the LPIPS loss |
| `CHANGES.md` | Every file changed or added, and why |

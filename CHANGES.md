# Changes in this folder (vs. Black-Hawk21/GAN-model-PE)

This folder is a local copy of the GAN-model-PE repository with **Cifrar-R**
added: the flood-resistant version of Cifrar, plus the importance-aware
handshake (ARQ) — the same encryption as Enc3-R / `enc3r_arq` in the
Semantic-Communication-Pipeline project. The original Cifrar is still there
and is still the default (`--cipher cifrar`), so earlier results reproduce.

Nothing here has been committed or pushed. `git status` / `git diff` show
every change against the original repository.

## New files

| File | What it is |
|---|---|
| `cifrar_r.cpp` | The Cifrar-R cipher (C++ → Python module `cifrar_r`). Same algorithm as `enc3_lib.cpp` (Enc3-R), plus erasure-aware decoding: flooded / nulled symbols are ignored instead of trusted. |
| `build_cifrar_r.sh` | Compiles `cifrar_r.cpp` (Linux and macOS) and runs a smoke test. |
| `cifrar_r_protocol.py` | Transmission schemes: one-way Cifrar-R, and the keyed handshake + importance-aware ARQ (header and high 4 bits of every value re-sent until acknowledged, low 4 bits best effort). |
| `secure_channel_r.py` | `CifrarRLatentLink` — drop-in alternative to `SecureLatentLink` for `main.py` / `evaluate.py` (same call, same `stats`). |
| `fec.py` | Forward error correction: repetition-n, Hamming(7,4) with resync after inserted bits, BPSK with erasure detection. |
| `test_cifrar_r.py` | CPU-only tests (no checkpoint): cipher, link, every attack × both Cifrar-R schemes; `--full` at real latent size. |
| `compare_ciphers.py` | Table: Cifrar vs Cifrar-R vs Cifrar-R + ARQ under every attack, at real latent size. |
| `CIFRAR_R.md` | How Cifrar-R works and how it differs from Cifrar (short, technical). |
| `docs/How_to_Run.pdf`, `docs/HOW_TO_RUN.md` | Step-by-step run guide: setup, commands, outputs, log statuses, options, attacks, troubleshooting, file map. |
| `docs/Cifrar-R_Explained.pdf` | The algorithm in simple English with diagrams: pipeline, both kinds of flooding, sender, receiver resync, fake-symbol erasure, handshake, results. |
| `results/cifrar_r_demo.jpg`, `results/compare_ciphers_15dB.*` | Example outputs used in the docs (GAN reconstructions, cipher comparison table). |
| `setup.sh` | One-time setup: environment, dependencies, build, checkpoint download, self-test. |
| `CHANGES.md` | This file. |
| `.gitignore` | Keeps the environment, build output, checkpoint and run logs out of git. |

## Changed files

| File | What changed | Why |
|---|---|---|
| `main.py` | `--cipher {cifrar, cifrar_r, cifrar_r_arq}` plus `--fec`, `--fec_n`, `--max_rounds`, `--erase_factor`, `--keep_unverified`; new attack options (`--burst_len`, `--burst_rate`, `--delete_rate`, `--flip_rate`, `--flip_run`); `--device auto` (CUDA → Apple MPS → CPU) and `--num_workers`; checkpoint loaded with `map_location`; output folder named `<attack>_<cipher>`. | Use the new cipher, and run on machines without CUDA. |
| `evaluate.py` | Same new options; extra CSV columns for Cifrar-R (`important_ok`, `chunk_loss`, `round_trips`); security plot shows "important bits intact"; `--device auto`. | Evaluate Cifrar-R across SNR. |
| `channel_attacks.py` | New digital-link attacks `bit_insertion` (bit flooding by insertion), `bit_deletion`, `targeted_flip`; `build_attack(args, for_link=False)` returns `NoAttack` for them on the analog path. | The insertion attack is the one that breaks the original Cifrar; inserting symbols into the analog latent would change its shape. |
| `test_secure_channel.py` | Attack table also covers the three new attacks (original Cifrar rejects all of them). | Keep the existing test suite passing. |
| `models/op/fused_act.py` | CUDA kernel built only when CUDA is available (and falls back if the build fails); PyTorch path used on CPU / MPS. | The model would not even import without CUDA. |
| `models/op/upfirdn2d.py` | Same as above. | Same. |
| `criteria/lpips/lpips.py` | Removed the hard-coded `.to("cuda")`; callers already move the module to their device. | Crashed on machines without CUDA. |
| `models/utils.py` | `PositionEmbedding` multiplies by its frequencies as Python floats instead of a CPU tensor. | On Apple-silicon GPUs (MPS), `cpu_scalar_tensor * mps_tensor` gives wrong values, so the generator produced garbage images on a Mac. Results on CPU / CUDA are bit-for-bit unchanged (the frequencies are powers of two). |
| `requirements.txt` | Added torch, torchvision, matplotlib, pybind11, ninja; `albumentations` moved to an optional comment (only used by `utils/`). | Everything needed to run is listed. |
| `README.md` | Setup and "How to run" instructions for this folder; Cifrar-R section and results. | Instructions. |

## Unchanged

`cifrar.py`, `secure_channel.py`, `CIFRAR.md`, `example_integration.py`, the models,
`utils/`, `data/` — the original Cifrar path behaves exactly as before.

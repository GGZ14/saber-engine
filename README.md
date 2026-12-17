# Saber Engine

A high-performance Rust inference engine for **AMD Radeon AI PRO R9700 (`gfx1201` / RDNA4)** with native **FITQ** (preferred) and **EXL3 v2** support, pure **D-Flash 2** speculative decoding, up to **1M-token context**, optional vision, and an OpenAI-compatible API.

> **FITQ is our preferred quantization format.** Every Saber model family loads `.fitq` directly with **zero disk repack**, **zero base checkpoint**, SHA-256 verification on open, and native RDNA4 GPU trellis (`t2`–`t6`) + `plain8` W8A8 kernels.
>
> **Flagship Qwen4-35B-A3B Release (FITQ `v1.0.3` + D-Flash 2 `t6`):**
> - **Target:** [`Launch80/Qwen4-35B-A3B-FITQ`](https://huggingface.co/Launch80/Qwen4-35B-A3B-FITQ) (`32.7 GB` on disk · `20.22 GiB` GPU weights · `0.0147` KL · `95.92%` Top-1 / `99.92%` Top-5 vs BF16)
> - **Drafter:** [`Launch80/Qwen4-35B-A3B-DFlash2-FITQ-t6`](https://huggingface.co/Launch80/Qwen4-35B-A3B-DFlash2-FITQ-t6) (`469 MB` on disk · `0.437 GiB` GPU weights · anchored to target)

---

## Performance at a Glance

Measured on **2× Radeon AI PRO R9700** (`210 W/card` for latest Qwen4 FITQ TP=2 Wave 5 + Tier 1; `300 W/card` for prior Qwen4 FITQ TP=1 & 300 W TP=2 prefill; `210 W/card` for EXL3/27B, cold prefix cache, BetterBench `--quick`):

| Model & Format | Single-Stream Decode (`b=1`) | Concurrency (`c=8`) | Prefill (`8k` / `32k` / `64k`) | Context |
|---|---:|---:|---:|---:|
| **Qwen4-35B-A3B · FITQ `v1.0.3` + D-Flash 2 `t6`** *(TP=2, preferred)* | **418.9–423.4 med / up to 599 tok/s** *(9.4 ms p50 / 10.4 ms p99 update)* | **998.5 agg tok/s** *(155.6/req · 136.5 ms TTFT p99)* | **17,161 / 16,494 / 15,763 tok/s** *(300 W: 18,734 / 18,264 / 17,119)* | 1,048,576 |
| **Qwen4-35B-A3B · FITQ `v1.0.3` + D-Flash 2 `t6`** *(1 GPU · TP=1)* | **316.9 med / up to 420 tok/s** *(12.8–13.4 ms update)* | **656.3 agg tok/s** *(102.2/req)* | **12,709 / 12,161 / 11,366 tok/s** | 1,048,576 |
| **Qwen4-35B-A3B · EXL3 v2** *(native, zero repack)* | **376–412 tok/s** *(10.6 ms update)* | **833.1 agg tok/s** | **13,465 / 13,424 / 12,826 tok/s** | 1,048,576 |
| **Qwen3.8-27B · MACaQ W4A8-NARI3 + D-Flash 2** *(TP=2 / TP=1)* | **229–237 tok/s** *(TTFT 38 ms)* | **644 agg tok/s** | **~5,200 tok/s** | 262,144 |
| **Inkling 2 Mini · NVFP4 + D-Flash 2** *(TP=2 / TP=1)* | Fast MoE *(22 GB self-contained)* | Multi-stream | High-throughput MXFP8/NVFP4 | Full |
| **Qwen3.8 Flash-Next · MACaQ** *(TP=2)* | MoE *(8-bit trunk + FP8 KV)* | Multi-stream | High-throughput | 262,144 |

**Qwen4-35B-A3B FITQ `v1.0.3` + D-Flash 2 `t6` — `TP=2` highlights (`210 W/card`, `SABER_ONE_PROC=1`, ragged batched prefill, `b=2` adaptive spec tree, pull zero-CU `ar_stream`, boot pre-capture, 36 s boot):**
- **Single-stream (`b=1`):** `418.9 tok/s` weighted median (`math 598.7`, `json 540.4`, `code 459.4`, `file_edit 416.3`, `summarization 404.6`, `reasoning 376.2` tok/s), **`9.4 ms` update p50 / `10.4 ms` update p99**, `41 ms` TTFT p50 *(greedy `b=1`: `json 614.8`, `math 635.6 tok/s`)*.
- **Concurrency sweep (`c=1 / 2 / 4 / 8`):** **`362.8 / 541.4 / 756.0 / 998.5 agg tok/s`** (`429.4 / 317.5 / 231.9 / 155.6` per-request median tok/s; TTFT p99 **`58.4 / 60.5 / 116.3 / 136.5 ms`** — `0` concurrency on-demand graph captures).
- **Prefill (`2k / 8k / 16k / 32k / 64k`):** **`12,662 / 17,161 / 16,892 / 16,494 / 15,763 tok/s`** at `210 W/card` (`2k` 1% low `12,503 tok/s`; at `300 W/card`: `13,395 / 18,734 / 18,265 / 18,264 / 17,119 tok/s`).

**Qwen4-35B-A3B FITQ `v1.0.3` + D-Flash 2 `t6` — 1-GPU `TP=1` highlights (single R9700 32 GB at `300 W`, 30 s boot):**
- **Single-stream (`b=1`):** `316.9 tok/s` weighted median (`json 420.0`, `math 389.9`, `code 346.9`, `file_edit 300.0`, `summarization 299.5`, `reasoning 297.2` tok/s), **`12.8–13.4 ms` update p50**, `52 ms` TTFT p50.
- **Concurrency sweep (`c=1 / 2 / 4 / 8`):** **`269.0 / 360.4 / 497.7 / 656.3 agg tok/s`** (`329.3 / 223.9 / 146.6 / 102.2` per-request median tok/s).
- **Prefill (`2k / 8k / 16k / 32k / 64k`):** **`9,826 / 12,709 / 12,433 / 12,161 / 11,366 tok/s`** *(99% high up to `12,923 tok/s` HTTP at 8k)*.

---

## Quick Start (Qwen4-35B-A3B FITQ in 3 Steps)

### Requirements

| Component | Requirement |
|---|---|
| **GPUs** | 1× or 2× AMD Radeon AI PRO R9700 (`gfx1201`) — `TP=2` default, `TP=1` single-card supported for Qwen4 FITQ, Qwen4 EXL3 v2, Qwen3.8-27B, and Inkling 2 Mini |
| **OS & Runtime** | Linux with ROCm kernel driver (`/dev/kfd`, `/dev/dri`) and **Podman or Docker** |
| **Storage** | Fast NVMe (`/mnt/nvme` by default, override with `SABER_NVME`) — `~34 GB` for Qwen4 FITQ + drafter |
| **Permissions** | User in `video` and `render` groups (`sudo usermod -aG video,render $USER`, then re-login) |

All builds and GPU runs execute inside the dev container — no host ROCm toolchain required.

### 1. Clone and Build the Container Image (One-Time)

```bash
git clone https://github.com/GGZ14/saber-engine.git && cd saber-engine
tools/build-image.sh
```

### 2. Download Qwen4-35B-A3B FITQ + D-Flash 2 Drafter

Requires the Hugging Face CLI (`pip install -U 'huggingface_hub[cli]'`). Downloads are resumable and need no login:

```bash
tools/fetch_packs.sh qwen4
```

This downloads [`Launch80/Qwen4-35B-A3B-FITQ`](https://huggingface.co/Launch80/Qwen4-35B-A3B-FITQ) and [`Launch80/Qwen4-35B-A3B-DFlash2-FITQ-t6`](https://huggingface.co/Launch80/Qwen4-35B-A3B-DFlash2-FITQ-t6) into `/mnt/nvme/models/fitq-qwen4/` (or `$SABER_NVME/models/fitq-qwen4/`).

### 3. Serve and Send a Request

```bash
# Builds the release binary on first run, boots both GPUs (TP=2), and waits for /v1/models on :8080
tools/serve_qwen4.sh

# Single-GPU (TP=1) on one 32 GB R9700:
tools/serve_qwen4.sh --tp 1

# On subsequent boots, skip the Rust build:
tools/serve_qwen4.sh --no-build
tools/serve_qwen4.sh --tp 1 --no-build
```

Test the OpenAI-compatible API:

```bash
curl -s http://localhost:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B-FITQ",
    "messages": [{"role": "user", "content": "Write a haiku about GPUs."}],
    "max_tokens": 128
  }'
```

The server exposes `/v1/models`, `/v1/chat/completions`, `/v1/completions`, and `/metrics`. Stop it anytime with `tools/serve_qwen4.sh stop`.

---

## Copy Our FITQ `v1.0.3` + D-Flash 2 Recipe

Want to reproduce our [`Launch80/Qwen4-35B-A3B-FITQ`](https://huggingface.co/Launch80/Qwen4-35B-A3B-FITQ) target and [`Launch80/Qwen4-35B-A3B-DFlash2-FITQ-t6`](https://huggingface.co/Launch80/Qwen4-35B-A3B-DFlash2-FITQ-t6) drafter (or apply the same recipe to another checkpoint)?

Built with [**FITQ**](https://github.com/Morrowmake/fitq) `v1.0.3`:

```bash
# 1. Quantize the Qwen4-35B-A3B target
#    Sensitivity-guided mixed t4/t6 routed experts, plain8 trunk/head/shared, int8 vision, TP=2 safe
FITQ_EXPERT_WIDTHS=4,t6 \
FITQ_ATTN_WIDTHS=8 \
FITQ_HEAD_WIDTHS=8 \
FITQ_SHARED_WIDTHS=8 \
python3 -m fitq quantize \
  --model Qwen/Qwen4-35B-A3B \
  --out ./Qwen4-35B-A3B-FITQ \
  --bpw 4.8 \
  --tp-safe 2 \
  --vision int8 \
  --mtp omit \
  --table t4 \
  --quality max \
  --moe-router-power 2 \
  --gpus 0,1

python3 -m fitq verify ./Qwen4-35B-A3B-FITQ

# 2. Quantize and anchor the D-Flash 2 t6 speculative drafter
python3 -m fitq drafter \
  --model incoai/Qwen4-35B-A3B-DFlash2 \
  --target ./Qwen4-35B-A3B-FITQ \
  --out ./Qwen4-35B-A3B-DFlash2-FITQ-t6 \
  --linear t6 \
  --rot-in-max 128 \
  --linear-re '(^|\.)(fc|(q|k|v|o|gate|up|down)_proj)\.weight$' \
  --device cuda

python3 -m fitq verify ./Qwen4-35B-A3B-DFlash2-FITQ-t6
```

### Measured Target Quality (`fitq eval --activation a8 --sim-tp 2`, 36 held-out docs / 39,521 tokens)

| Metric | FITQ `v1.0.3` (`Launch80/Qwen4-35B-A3B-FITQ`) |
|---|---:|
| **Pooled / Macro / Domain-Macro KL vs BF16** | **`0.01471`** / **`0.01332`** / **`0.01354`** |
| **Top-1 / Top-5 Match vs BF16** | **`95.92%`** / **`99.92%`** |
| **Perplexity** (`BF16 → quant`) | `2.8985 → 2.9027` (`+0.15%`) |
| **Storage / GPU Footprint** | `32.74 GB` on disk · **`20.22 GiB`** text GPU weights |

---

## Supported Formats & Models

### 1. Native FITQ (Preferred — Zero Repack)

Any `.fitq` file or directory works out of the box via the unified launcher `tools/serve.sh` or model-specific launchers. See [`docs/FITQ-GUIDE.md`](docs/FITQ-GUIDE.md) for the full architecture and options.

```bash
# Auto-detects Qwen4 MoE, Dense 27B, or Inkling 2 from .fitq and finds sibling D-Flash 2 drafters
tools/serve.sh --model /path/to/model-fitq-dir --drafter /path/to/drafter-fitq-dir
```

### 2. Native EXL3 v2 (Zero Repack — TP=2 & TP=1)

Saber Engine also runs **EXL3 v2** `Qwen4-35B-A3B` checkpoints natively on RDNA4 (`gfx1201`) in both **TP=2** (2 GPUs) and **TP=1** (single 32 GB R9700) with custom `exl3` DPP16 kernels, resident PLE, and D-Flash 2 speculative decoding — just point `PACK` at the EXL3 directory:

```bash
# Dual-GPU (TP=2):
PACK=/path/to/Qwen4-35B-A3B-EXL3-v2-24GB tools/serve_qwen4.sh --no-build

# Single-GPU (TP=1):
PACK=/path/to/Qwen4-35B-A3B-EXL3-v2-24GB tools/serve_qwen4.sh --tp 1 --no-build
```

### 3. All Published Models & Launchers

| Model | Format & Weights | Download | Serve |
|---|---|---|---|
| **Qwen4-35B-A3B** *(flagship)* | FITQ `v1.0.3` ([`Launch80/Qwen4-35B-A3B-FITQ`](https://huggingface.co/Launch80/Qwen4-35B-A3B-FITQ)) + D-Flash 2 `t6` ([`Launch80/Qwen4-35B-A3B-DFlash2-FITQ-t6`](https://huggingface.co/Launch80/Qwen4-35B-A3B-DFlash2-FITQ-t6)) · `33.2 GB` | `tools/fetch_packs.sh qwen4` | `tools/serve_qwen4.sh` |
| **Qwen3.8-27B** *(TP=2 / TP=1)* | MACaQ W4A8-NARI3 ([`Launch80/Qwen3.8-27B-MACaQ-W4A8-NARI3-SABER`](https://huggingface.co/Launch80/Qwen3.8-27B-MACaQ-W4A8-NARI3-SABER)) + D-Flash 2 · `28 GB` | `tools/fetch_packs.sh 27b-macaq-w4a8-nari3` *(or `-tp1`)* | `tools/serve_27b.sh` *(or `--tp 1`)* |
| **Inkling 2 Mini** *(TP=2 / TP=1)* | NVFP4 ([`Launch80/Inkling-2-Mini-NVFP4-SABER`](https://huggingface.co/Launch80/Inkling-2-Mini-NVFP4-SABER)) + D-Flash 2 · `22 GB` | `tools/fetch_packs.sh inkling` | `tools/serve_inkling.sh` |
| **Qwen3.8 Flash-Next** *(TP=2)* | MACaQ MoE ([`Launch80/Qwen3.8-Flash-Next-MACaQ-SABER`](https://huggingface.co/Launch80/Qwen3.8-Flash-Next-MACaQ-SABER)) · `211 GB` | `tools/fetch_packs.sh flashnext` | `tools/serve_flashnext.sh` |

---

## Browser Console, Setup Wizard & Model Registry

- **Browser Console (`saber ui`):** Live throughput/latency dashboard, setup wizard, usage history, and per-label API keys on `http://127.0.0.1:8090/`. Full docs in [`docs/CONSOLE.md`](docs/CONSOLE.md).
  ```bash
  tools/serve_console.sh            # launch web UI on :8090
  tools/serve_console.sh --mock     # preview without GPUs
  ```
- **Guided Terminal Wizard:** Interactive Python TUI (stdlib only) to verify GPUs, pull weights, configure flags, and start/stop the server:
  ```bash
  tools/saber-setup
  ```
- **Model Registry CLI (`saber models`):** List, pull, inspect, and serve registered 27B packs (see [`docs/MODELS.md`](docs/MODELS.md)):
  ```bash
  saber models                      # list published models
  saber models pull nari3           # pull target + drafter (sha256-verified)
  saber serve --model nari3         # serve on :8080
  ```

---

## Common Options & Day-to-Day Usage

### Podman or Docker

Every script in `tools/` uses **Podman** when installed and falls back to **Docker** automatically. Override with `SABER_CONTAINER=docker` (or `podman`). SELinux hosts are handled automatically (`--security-opt label=disable`).

### Key Environment Variables & Flags

| Setting | Default | Description |
|---|---|---|
| `PORT` | `8080` | HTTP listen port |
| `SABER_NVME` | `/mnt/nvme` | Storage root containing `models/`, `saber-packs/`, and `saber-kv/` |
| `PACK` | auto-detected | Path to a `.fitq` file/dir, EXL3 dir, or Saber pack (`serve_qwen4.sh`) |
| `FN_DRAFT_PACK` | auto-detected | Path to a `.fitq` or packed D-Flash 2 drafter (`FN_SPEC=off` disables speculation) |
| `MAX_CTX` | `1048576` *(Qwen4)* / `262144` *(27B)* | Max context length |
| `SABER_P2P_MODE` | `sdma` | Qwen4 TP2 uses lossless BF16 pulls on eligible large eager prefills and exact reductions elsewhere. Set `exact` to force one-shot reductions. `band` allows lossy WHT6. See [GPU peer transport](docs/GPU-P2P-REVIEW.md). |
| `SABER_ONE_PROC` | `1` | Single-process dual-GPU `TP=2` (direct UVA P2P, shared FITQ/EXL3 container & embeddings, faster boot & lower step latency; supported across Qwen4, 27B, and Inkling; set `0` for legacy two-process mode) |
| `SABER_PF_HC_SP` | `1` | Sequence-parallel Hyper-Connections on `TP=2` prefill (`m >= 512`, bit-exact; cuts HC prefill latency nearly in half; set `0` to disable) |
| `--no-build` | off | Reuse the existing release binary instead of rebuilding |
| `--fn-hc-backend` | `auto` | Select Qwen4 FITQ [hyperconnection mixers](docs/QWEN4-HC.md). Use `bf16` to avoid HC8 requantization, `native` for compact FITQ storage, or `hc8` for speed. |
| `--fn-gdn-state-f32` | off | Use FP32 recurrent state and verification snapshots. See [Qwen4 GDN precision and benchmarks](docs/QWEN4-GDN.md). |
| `--fn-thinking off` | `on` | Disable default thinking mode on Qwen4 / Flash-Next |
| `--fn-vision lazy\|on\|off` | `lazy` | Enable/disable image input (`--vision lazy\|on\|off` for 27B) |
| `stop` | — | Stop the running server container (e.g. `tools/serve_qwen4.sh stop`) |

### Multimodal (Images)

Pass OpenAI-style `image_url` data URIs to `/v1/chat/completions` when vision is enabled (`--fn-vision lazy` on Qwen4/Flash-Next or `--vision lazy` on 27B):

```bash
IMG=$(base64 -w0 photo.jpg)
curl -s http://localhost:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B-FITQ",
    "messages": [{"role": "user", "content": [
      {"type": "text", "text": "What is in this picture?"},
      {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'"$IMG"'"}}
    ]}],
    "max_tokens": 200
  }'
```

### Troubleshooting

| Symptom | Fix |
|---|---|
| `permission denied` on `/dev/kfd` or `/dev/dri/renderD*` | Run `sudo usermod -aG video,render $USER` and log in again. |
| `port 8080 is already in use` | Stop the running server (`tools/serve_qwen4.sh stop`) or pass `PORT=8100`. |
| `no pack, .fitq, or EXL3 dir at ...` | Run `tools/fetch_packs.sh qwen4` or set `PACK=/path/to/model`. |
| Container logs | `podman logs -f saber-qwen4-serve` (or `docker logs -f ...`). |
| Exit code `86` | A rank hit a fatal error — check the last line of container logs (`saber: FATAL rank R: ...`). |

---

## Optional: NVMe-to-VRAM P2P (`amdgpu.p2pmem_mb`)

`tools/kernel/fn71/` includes an optional Linux kernel patch (`CONFIG_PCI_P2PDMA`) that registers a PCI P2PDMA VRAM pool (`amdgpu.p2pmem_mb=2048`) so NVMe loads stream directly to GPU VRAM at ~10 GB/s without touching host memory bandwidth. Saber automatically uses P2P when present and falls back cleanly to host RAM otherwise.

---

## Development & Repository Layout

```bash
tools/dev.sh cargo test --workspace                    # run Rust tests in dev image
tools/dev.sh cargo build --release -p saber-cli        # build release binary
tools/hipcc.sh crates/saber-kernels/hip/<k>.hip out.hsaco
cargo fmt --all --check && cargo clippy --workspace --all-targets -- -D warnings
```

| Path | Description |
|---|---|
| `crates/saber-cli` | `saber` binary (`serve`, `engine`, `models`, `ui`, `probe`, `gate`) |
| `crates/saber-engine`, `-exec`, `-plan`, `-sched` | Core inference engine, execution graphs, launch planner, scheduler |
| `crates/saber-kernels`, `prebuilt/gfx1201` | HIP kernel sources and compiled `gfx1201` code objects + manifests |
| `crates/saber-mem`, `-model` | Native FITQ, EXL3 v2, and pack readers + model definitions |
| `crates/saber-serve`, `crates/saber-console`, `ui/` | OpenAI HTTP server and browser console SPA |
| `tools/` | Launchers, `fetch_packs.sh`, `saber-setup`, kernel generators, verification tools |
| `docs/` | [`FITQ-GUIDE.md`](docs/FITQ-GUIDE.md), [`FITQ-PROFILE.md`](docs/FITQ-PROFILE.md), [`CONSOLE.md`](docs/CONSOLE.md), [`MODELS.md`](docs/MODELS.md) |

---

## License

Saber Engine is licensed under the [**Apache License 2.0**](LICENSE) (Copyright 2026 GGZ14). If you redistribute it or a fork, keep [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) intact.

Exceptions: `tools/kernel/fn71/` contains a Linux kernel patch under GPL-2.0, and downloaded model weights retain their respective upstream licenses.

<h1 align="center">Inkling-2-Mini (FITQ 2.89 bpw) on 1× RTX 3090 (24 GB)</h1>

<p align="center">
  <sub>by <a href="https://x.com/Morrowmake">Morrowmake</a> · <code>1× 24 GB</code> RTX 3090 (<code>sm_86</code>) · TensorFold 1.3.7</sub>
  <br><br>
  <a href="https://x.com/Morrowmake" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Follow%20on%20X-@Morrowmake-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow @Morrowmake on X" height="28" /></a>
  <a href="https://github.com/Morrowmake/fitq" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/FITQ%20Format-Spec%20%26%20Vectors-D97706?style=for-the-badge" alt="FITQ Format Specification" height="28" /></a>
</p>

<p align="center">
  <img src=".github/sparkdash-inkling2-2p89bpw-rtx3090.webp" alt="Inkling-2-Mini 2.89 bpw sparkDash Benchmark on 1× RTX 3090 (24 GB, 350 W stock)" width="100%" />
</p>

Dockerized serving recipe for **[`Morrowmake/Inkling-2-Mini-FITQ-2.89bpw-Morrowmake`](https://huggingface.co/Morrowmake/Inkling-2-Mini-FITQ-2.89bpw-Morrowmake)** (`v1.0.2`, `10.431 GB` on disk / `9.412 GiB` text GPU weights) with the standalone **[`Morrowmake/Inkling-2-Mini-DFlash2-FITQ-6.00bpw-Morrowmake`](https://huggingface.co/Morrowmake/Inkling-2-Mini-DFlash2-FITQ-6.00bpw-Morrowmake)** drafter (`500.4 MB`) on a `24 GB` NVIDIA RTX 3090 using **TensorFold 1.3.7** (`420bd93fbe` + [`patches/`](patches/)).

> **Have a `64 GB` GPU (`CMP 170HX` / `A100`)?** See [`Morrowmake/Inkling-2-Mini-CMP-170HX-TensorFold`](https://github.com/Morrowmake/Inkling-2-Mini-CMP-170HX-TensorFold) (`4.70 bpw`, `15.90 GB`).
>
> **Hardware status:** Hardware testing and tuning cover **NVIDIA Ampere (`sm_80` / `sm_86`)** only. Newer NVIDIA GPUs (`sm_89` / `sm_120` / `sm_121`) and Apple Silicon (`Metal`) are not yet hardware-tested or tuned.

---

## Quick Start

```bash
git clone https://github.com/Morrowmake/Inkling-2-Mini-RTX-3090-TensorFold.git
cd Inkling-2-Mini-RTX-3090-TensorFold
./start.sh
```

On the first run, `./start.sh` automatically runs `./scripts/prepare.sh` to:
1. Build `tensorfold-fitq:420bd93-sm86` from pinned upstream TensorFold (`420bd93fbec9b019e5c3b3f3b317e9169892e963`) + `patches/0001`–`0014` using pinned Zig `0.17.0` and `libtfgrammar.so` (`xgrammar v0.2.8`).
2. Download the model and DFlash2 drafter into `$HOME/models/hf/` via resumable `curl` (`HF_TOKEN` is sent if set) and verify `FITQ` magic bytes and pinned SHA-256 checksums.
3. Validate serving flags, launch the container on `GPU 0` (`1 × 256K` context, `int8` KV, DFlash2), wait for `/health`, and run a live `/v1/chat/completions` smoke test.

Stop cleanly with `./stop.sh`. Preview the Docker command without launching via `DRY_RUN=1 ./start.sh`.

```bash
curl -s http://127.0.0.1:8000/v1/models

curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "inkling2-mini",
  "messages": [{"role": "user", "content": "Write a Python fibonacci function."}],
  "max_tokens": 512
}'
```

---

## Updating

```bash
git pull && ./start.sh restart
```

`./start.sh restart` automatically detects patch changes, skips re-downloading and re-verifying already-checked weights, reuses cached CUDA/Zig Docker layers (and BuildKit Zig cache), rebuilds only the patched engine, and restarts the server cleanly.

---

## Requirements

- Linux host with Docker and the NVIDIA Container Toolkit (`--gpus`)
- `1× 24 GB` NVIDIA GPU (`RTX 3090` / `sm_86`)
- `>= 15 GB` free disk under Docker root for the image build + `~11 GB` for checkpoints
- `>= 6 GiB` free host RAM (`HOST_MEM_FLOOR_GIB=6`)

---

## Presets & VRAM Sizing (`24 GB` GPU)

After text weights (`9.412 GiB`, `9.715 GiB` total file with vision), the standalone DFlash2 drafter (`0.48 GiB`), scratch, and the `1 GiB` VRAM reserve, a `24 GB` RTX 3090 has **`~11.1 GiB` free** for active KV streams and the GPU prompt cache. TensorFold pre-allocates `PARALLEL × CONTEXT` upfront and gives remaining VRAM to the GPU prompt cache. With `--kv-cache int8` (default), global KV memory is cut by `45.6%` (`~16.25 MiB / 1K tokens` + `~0.35 GiB` fixed sliding-window state per stream).

| Preset | Command | Active Streams (`PARALLEL × CONTEXT`) | Leftover GPU Prompt Cache |
|---|---|---|---:|
| **`1 × 256K` *(default)*** | `./start.sh` | `1 × 256K` (`~4.7 GiB`) | `~6.4 GiB` |
| **`2 × 128K`** | `PARALLEL=2 CONTEXT=131072 ./start.sh restart` | `2 × 128K` (`~4.8 GiB`) | `~6.3 GiB` |
| **`4 × 64K`** | `PARALLEL=4 CONTEXT=65536 ./start.sh restart` | `4 × 64K` (`~5.7 GiB`) | `~5.4 GiB` |
| **`8 × 64K`** | `PARALLEL=8 CONTEXT=65536 ./start.sh restart` | `8 × 64K` (`1.40 GiB`/stream) | `0.6 GiB` |
| **`1 × 512K`** | `PARALLEL=1 CONTEXT=524288 ./start.sh restart` | `1 × 512K` (`~9.0 GiB`) | `~2.1 GiB` |

---

## Performance (`1× RTX 3090`, `24 GB`, Stock `350 W`, `2.89 bpw`, `--kv-cache int8`, DFlash2)

### `sparkDash PrefillBench` (`4K–256K`, `--context 266240 --parallel 1`, `6.3 GiB` prompt cache, `22.0 GiB` peak VRAM)

| Context | Actual Prompt Tokens | Prefill Speed (tok/s) | Median TTFT |
|---|---:|---:|---:|
| `4K` | `4,127` | `10,112.8` | `0.46 s` |
| `8K` | `8,226` | `9,633.5` | `0.90 s` |
| `16K` | `16,417` | `9,249.5` | `1.82 s` |
| `32K` | `32,802` | `8,360.9` | `3.97 s` |
| `64K` | `65,569` | `6,876.8` | `9.58 s` |
| `128K` | `131,104` | `5,077.0` | `25.87 s` |
| `256K` | `262,178` | `3,351.4` | `78.28 s` |

### `sparkDash DecodeBench` (`C1–C8` at `64K`, `--context 65536 --parallel 8 --thinking-budget 1 --top-k 20`, `23.2 GiB` peak VRAM)
`45 / 45` streams OK (`0` failures; `100%` direct content on first token; `64.5%` DFlash2 accept rate):

| Concurrency | Prose — Aggregate *(Mean / user)* | Code — Aggregate *(Mean / user)* | Structured — Aggregate *(Mean / user)* |
|---:|---:|---:|---:|
| `1` | `238.2 tok/s` *(238.2)* | `332.7 tok/s` *(332.7)* | `523.6 tok/s` *(523.6)* |
| `2` | `327.4 tok/s` *(166.8)* | `542.5 tok/s` *(291.9)* | `838.3 tok/s` *(419.2)* |
| `4` | `427.6 tok/s` *(117.5)* | `540.8 tok/s` *(176.2)* | `1,141.9 tok/s` *(285.5)* |
| `8` | `625.3 tok/s` *(83.5)* | `938.6 tok/s` *(130.6)* | `1,732.1 tok/s` *(216.7)* |

### Checks & Quality Summary
- **`v1.0.2` upgrade (`fitq v1.0.2`, current `main`):** Re-quantized with `fitq v1.0.2`, cutting forward KL by **`-34.56%`** (`0.036901 → 0.024150`, `68 / 72` held-out docs improved), raising Top-1 agreement from `94.60% → 96.05%`, and lowering `Δ PPL` from `+2.03% → +0.71%` (`9.412 GiB` text GPU weights; prior `v1.0.1` weights preserved at Hugging Face tag `v1.0.1`).
- **Decode reference (`1u / 4u / 8u / 16u`):** `163.8 / 422.1 / 636.7 / 944.9 tok/s` (drafting OFF) · `257.6 / 664.1 / 871.4 / 1,062.0 tok/s` (DFlash2).
- **Earlier `v1.0.1` external validation (`240` documents, `1.03M` tokens):** `96.10%` overall top-1 agreement (`97.79%` code, `97.84%` structured data, `96.02%` tool/agent) at `10.096 GB` vs `20.19 GB` original.
- **Parity & shutdown:** `16 / 16` greedy replies bit-identical (`OFF 1u == OFF 16u == DFlash2 1u` and `sm_86 == sm_80`); clean `SIGTERM` exit (`rc=0`).

---

## Configuration & Environment Overrides

All settings live in [`scripts/config.sh`](scripts/config.sh) and can be overridden via environment variables or a local `.env` file:

| Variable | Default | Purpose |
|---|---|---|
| `GPU_ID` | `0` | Host GPU index passed to Docker `--gpus device=$GPU_ID` |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | Listen address and port |
| `CONTEXT` / `PARALLEL` | `262144` / `1` | Window length and concurrent stream slots |
| `KV_DTYPE` | `int8` | Global KV cache precision (`int8` or `bf16`) |
| `DRAFTS` | `1` | `1` enables DFlash2 (`--drafter`), `0` passes `--no-drafts` |
| `THINKING` / `REASONING_EFFORT` | `1` / *(unset)* | Thinking mode toggle and effort override |
| `VISION` / `VISION_URLS` | `1` / `0` | Enable vision tower (`--vision`, `--vision-urls`; pass `VISION=0` for text-only) |
| `PROMPT_CACHE_GIB` | *(auto)* | Cap GPU prompt cache size in GiB |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `1` | VRAM reserve in GiB (raise to `2`–`3` if GPU drives a desktop) |
| `TENSORFOLD_API_KEY` | *(unset)* | Optional bearer token for the API (passed into container by name only) |
| `HF_TOKEN` | *(unset)* | Optional Hugging Face token for `scripts/fetch.sh` |
| `MODEL_DIR` / `DRAFTER_DIR` | `$HOME/models/hf/...` | Local checkpoint directories |

Extra CLI arguments passed to `./start.sh` are appended to `tensorfold-native serve` after the defaults.

---

## Layout & Licence

- [`start.sh`](start.sh) / [`stop.sh`](stop.sh) — Container lifecycle, pre-flight checks, smoke test, and graceful shutdown
- [`scripts/`](scripts/) — [`config.sh`](scripts/config.sh), [`prepare.sh`](scripts/prepare.sh), [`fetch.sh`](scripts/fetch.sh), [`banner.sh`](scripts/banner.sh)
- [`patches/`](patches/) — `0001`–`0007` bit-exact upstream patches + `0008`–`0012` FITQ, `--kv-cache int8`, gated kernel, zero-shadow-cache prefill, and upstream review correctness patches
- **Licence:** Apache License 2.0 (`Copyright 2026 Morrowmake`, see [`LICENSE`](LICENSE)).

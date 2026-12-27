# Standalone vLLM Docker & Compose Setup

This setup replaces the upstream `lmsysorg/sglang` base image (`docker/Dockerfile`) with a standalone, SGLang-free multi-stage vLLM image on **CUDA 13.2.1**, cutting the image size from **72.3 GB to 20.1 GB**, and wires up a one-command model download, 2-bit head screen build, persistent JIT/autotune/compute caches, and serving stack via Docker Compose.

## Files added / modified

- [`Dockerfile`](Dockerfile) — 5-stage build (`engine-src`, `cuda-base`, `ext-builder`, `builder`, `runtime`), no SGLang dependency:
  1. `engine-src` (`alpine/git`): fetches `mistral/Mistral5-NemoChonk-Preview` at commit `16916ca8d880553d3fa46e40715654c1b6d2f2c3`, applies all 7 diffs in `patches/` in the same order as `build.sh`, and strips `.git`/`/patches`.
  2. `cuda-base` (`nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04`): shared CUDA devel + build toolchain base.
  3. `ext-builder`: compiles `q2head/screen.cu` (`screen.so`) and `moe4/moe4.cu` (`libnemo_moe4.so`) for `sm_121a` in parallel with `engine-src`.
  4. `builder`: creates `/opt/venv` (Python 3.12 via `uv`), installs `torch==2.14.0+cu132`, `requirements/cuda.txt`, and the pinned `aarch64` vLLM wheel (`--mount=type=cache` for `uv`), overlays the patched `vllm/` tree, patches and builds FlashInfer `fused_moe_120` + `b12x`, and installs `nemo_q2_head` and `nemo_moe4`.
  5. `runtime` (`nvidia/cuda:13.2.1-cudnn-runtime-ubuntu24.04`): copies `/opt/venv`, `/root/.cache/flashinfer` (kept as a **real directory**, not a symlink, so Docker bind-mounting doesn't rewrite `build.ninja` paths), `/opt/flashinfer-cache` (immutable seed for empty bind mounts), and `/usr/local/cuda/lib64/stubs`, keeps `gcc`/`g++`/`python3-dev`/`ninja-build` for Triton and on-demand FlashInfer JIT, wires `/usr/local/cuda/{include,bin,nvvm}` to the venv's bundled `nvidia/cu13` (so `fused_moe_120`'s `build.ninja` never invalidates at startup), and sets `MAX_JOBS=${RUNTIME_MAX_JOBS:-2}`. Bundles `tuning/` manifests plus `/tuning-presets/` so `TRUNK=nvfp4|mixed|fp8` can switch without remounting.
- [`docker-compose.yml`](docker-compose.yml) — Two services:
  - `model-download`: uses minimal `python:3.12-slim` (205 MB) running `compose-script/download-model.py`.
  - `nemochonk`: waits for `model-download` (`service_completed_successfully`), runs `compose-script/entrypoint.sh`, mounts `./models/...`, `./state`, `./state/flashinfer:/root/.cache/flashinfer`, `./state/nv-compute-cache:/root/.nv/ComputeCache`, `./state/triton:/root/.triton`, and `./state/dj:/root/.dj`, exposes port `8000`, and defines a `/health` check (`start_period: 900s`).
- [`compose-script/download-model.py`](compose-script/download-model.py) — Skips both `pip install` and network access when `SKIP_DOWNLOAD=1` or when all shards listed in `consolidated.safetensors.index.json` are already present and non-empty; otherwise installs `huggingface_hub` on demand and calls `snapshot_download`.
- [`compose-script/entrypoint.sh`](compose-script/entrypoint.sh) — Bash entrypoint (`set -euo pipefail`) mirroring `start.sh` flags and env vars, exporting `MAX_JOBS` (default `2`), computing `NEMO_MEMORY_CAP = MEMORY + 0.04`, seeding `/root/.cache/flashinfer` from `/opt/flashinfer-cache` on an empty bind mount, building `/state/q2-head-g64-v1.pt` on first boot, and running `exec python -m vllm.entrypoints.cli.main serve ...`.
- [`.env.example`](.env.example) — Documents all configurable environment variables.
- [`.gitignore`](.gitignore) — Added `models/`.

Existing upstream files (`build.sh`, `start.sh`, `docker/Dockerfile`) were left untouched.

## Image size progression

| Image | Base | Size |
| --- | --- | ---: |
| `nemochonk-spark:nvfp4` (upstream) | `lmsysorg/sglang` | 72.3 GB |
| `nemochonk-spark:nvfp4-vllm` (13.0.3 test) | `nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04` | 25.6 GB |
| `nemochonk-spark:nvfp4-vllm-cu132` | `nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04` | 26.0 GB |
| `nemochonk-spark:nvfp4-vllm` (**current**) | `nvidia/cuda:13.2.1-cudnn-runtime-ubuntu24.04` | **20.1 GB** |
| `python:3.12-slim` (downloader) | — | 205 MB |

Key size wins:
- Dropped SGLang and its unused dependencies, plus a mismatched `flashinfer-cubin==0.7.4` (eliminating FlashInfer version warnings).
- Used a BuildKit cache mount for `uv` instead of persisting `/root/.cache/uv` (5.4 GB in the upstream image).
- Switched the final stage from CUDA `devel` to `runtime` (−6.0 GB) while reusing the CUDA 13.2 headers/compiler already bundled inside `torch==2.14.0+cu132`.

## Usage

```bash
cp .env.example .env      # optional: customize CONTEXT, SEQS, PORT, etc.
docker compose up -d      # builds (if needed), downloads weights, builds Q2 screen, starts server
```

Override options inline without editing `.env`:

```bash
CONTEXT=524288 SEQS=4 KEEP_ROWS=14 TRUNK=nvfp4 PORT=8000 docker compose up -d
```

Force a rebuild after modifying `Dockerfile`:

```bash
docker compose up --build -d
```

Check health and run smoke tests:

```bash
NANO_URL=http://127.0.0.1:8000 python3 eval/checks.py smoke
NANO_URL=http://127.0.0.1:8000 python3 eval/checks.py bench
```

### Key environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `IMAGE` | `nemochonk-spark:nvfp4-vllm` | Serving image tag |
| `BASE_IMAGE` | `nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04` | Build-stage CUDA devel image |
| `RUNTIME_IMAGE` | `nvidia/cuda:13.2.1-cudnn-runtime-ubuntu24.04` | Final-stage CUDA runtime image |
| `DOWNLOADER_IMAGE` | `python:3.12-slim` | Minimal downloader image |
| `MAX_JOBS` / `RUNTIME_MAX_JOBS` | `2` / `2` | Build vs runtime JIT ninja parallelism |
| `HF_MODEL_REPO` | `sojufx/NemoChonk-Nano-95B-A7B-Lean-NVFP4` | Hugging Face weights repo |
| `MODEL_DIR` | `./models/NemoChonk-Nano-95B-A7B-Lean-NVFP4` | Local weights path (gitignored) |
| `STATE_DIR` | `./state` | Persistent Q2 screen, autotune, and FlashInfer cache |
| `SKIP_DOWNLOAD` / `FORCE_DOWNLOAD` | `0` / `0` | Bypass or force weight download |
| `BIND_HOST` / `PORT` | `127.0.0.1` / `8000` | API bind address and port |
| `CONTEXT` | `1048576` | Max prompt + output tokens |
| `SEQS` | `4` | Max concurrent users / parallel slots |
| `MEMORY` | `0.75` | GPU memory fraction for vLLM |
| `PREFILL_CHUNK` | `8192` | Max batched tokens per prefill step |
| `KEEP_ROWS` | `14` | Expert layers kept prompt-ready in memory |
| `TRUNK` | `nvfp4` | `nvfp4` \| `mixed` \| `fp8` |
| `TOPK` | `adaptive` | `adaptive` (6–10 experts) \| `full` (10) |
| `MTP` / `DRAFT_VOCAB` | `1` / `1` | Speculative tokens / 49K Lean drafter vocab |

### Persistent state (`./state/`)

- `q2-head-g64-v1.pt` (241 MB) — generated once on first start when `Q2_HEAD=1 && FP8_HEAD=1`.
- `autotune/` — FlashInfer managed autotune cache.
- `flashinfer/` (159 MB) — compiled FlashInfer JIT cache (`fused_moe_120`, `b12x_moe_sm121a_cute_dsl`, `fp4_gemm_cutlass_sm120`, `sampling`, `trtllm_utils`), pre-seeded from the live container.
- `nv-compute-cache/` (171 MB) — NVIDIA driver CUDA/PTX JIT compute cache (`/root/.nv/ComputeCache`), pre-seeded from the live container.
- `triton/` (82 MB) — compiled Triton kernels (`/root/.triton`), pre-seeded from the live container.
- `dj/` (168 KB) — DeepGEMM `sm_121f` cubin cache (`/root/.dj`), pre-seeded from the live container.

## Verification results

Tested on **NVIDIA GB10** (`sm_121`, host driver `580.196.07` reporting CUDA `13.0`, serving with `CONTEXT=524288`, `SEQS=4`, `MEMORY=0.75`):

- **CUDA 13.2.1 runtime compatibility**: `torch==2.14.0+cu132`, `nvcc 13.2.78`, zero SGLang packages, zero FlashInfer cubin warnings.
- **No-rebuild FlashInfer**: `gen_cutlass_fused_moe_sm120_module().build_and_load()` returned in **1.02s**.
- **Runtime JIT**: Triton kernel compile/execute and FlashInfer `rmsnorm` JIT both succeeded inside the `runtime` image using `/usr/local/cuda` symlinked to `nvidia/cu13`.
- **Custom extensions**: `nemo_moe4` (`nemo_moe4_expand`, `nemo_moe4_run`) and `nemo_q2_head` (`screen`) passed GPU launches; all patched vLLM modules (`0.35.0rc1.dev1031+g5443de9e9`) and `vllm serve --help` passed.
- **End-to-end model download & serve**: `nemochonk-lean-download` downloaded all 11 files (~70 GB) in 12m03s; weights loaded in 12.9s (70.41 GiB); reduced 49,280-token FP8 MTP head enabled; server became healthy at `http://127.0.0.1:8000/health`.
- **KV cache**: dtype `fp8_ds_mla` (`BLHNC`, block size `1280` across 5 groups), extensible pool sized to **2,084 blocks (14.76 GiB) = 2,564,826 tokens** (**4.89×** concurrency at `524,288` context; pre-warmup profile showed `18.23 GiB`).
- **Smoke tests (`eval/checks.py smoke`)**: all 4 passed in 11s (`math`, `code`, `tool` calling `lookup_weather`, and `image` vision).

### Decode benchmark (`eval/checks.py bench`, 512 tokens, temp 0)

| Case | Result | Per-request (c4) | README ref |
| --- | ---: | --- | ---: |
| Code, c1 | **98.8 tok/s** (TTFT `0.14s`) | — | 98.9 tok/s |
| Prose, c1 | **96.5 tok/s** (TTFT `0.17s`) | — | 99.4 tok/s |
| Code, c4 aggregate | **227.5 tok/s** | `[58.9, 59.0, 59.1, 60.5]` | 222.7 tok/s |
| Prose, c4 aggregate | **224.0 tok/s** | `[59.4, 59.6, 57.7, 59.8]` | 221.6 tok/s |

### Cold prefill benchmark (`cached_tokens=0`, end-to-end TTFT, temp 0)

| Case | Prompt tokens | TTFT | Prefill throughput |
| --- | ---: | ---: | ---: |
| 19k #1 | 17,570 | 3.905s | **4,499.3 tok/s** |
| 19k #2 | 17,569 | 3.799s | **4,625.2 tok/s** |
| 35k #1 | 32,061 | 6.932s | **4,624.8 tok/s** |
| 35k #2 | 32,061 | 6.941s | **4,619.3 tok/s** |

*(Includes HTTP, tokenization, and first-token decode overhead; README cites ~5.0K tok/s.)*

## Operational notes

- On the first boot before `RUNTIME_MAX_JOBS=2` was added, FlashInfer's on-demand `fp4_gemm_cutlass_sm120` JIT compile ran unbounded parallel `ninja` jobs alongside 70.4 GiB of loaded weights and hit one OOM kill (`code=137`, `RestartCount=1`), then succeeded on restart using partial `.o` files. With `MAX_JOBS=2` and persistent `./state/{flashinfer,nv-compute-cache,triton,dj}`, subsequent cold starts avoid both the OOM and recompilation.
- **Symlink fix**: An earlier draft symlinked `/root/.cache/flashinfer -> /opt/flashinfer-cache`, which caused Docker to mount `./state/flashinfer` at `/opt/flashinfer-cache` and FlashInfer to rewrite `fused_moe_120/build.ninja`, triggering a full runtime rebuild. *(That rebuild accidentally stress-tested `MAX_JOBS=2` beside loaded weights: `52 GiB` available RAM, `RestartCount=0`, `OOMKilled=false`.)* Keeping `/root/.cache/flashinfer` as a real directory (with `/opt/flashinfer-cache` as a separate seed) eliminates the rebuild completely.
- **Build vs runtime `MAX_JOBS`**: When the server is stopped (115 GiB RAM free), pass `MAX_JOBS=8 docker compose up --build -d` (keeping `RUNTIME_MAX_JOBS=2`) so `fused_moe_120` builds faster or hits the cached BuildKit layer (~6–9 GB RSS per `cicc` job).
- **Latest post-fix verification** (`Health=healthy`, `RestartCount=0`, `OOMKilled=false`, `MAX_JOBS=2`, zero recompilation on startup): smoke tests all passed (`math`, `code`, `tool`, `image`); decode bench measured **96.5 tok/s** (code c1), **96.6 tok/s** (prose c1), **221.7 tok/s** (code c4 agg), and **219.2 tok/s** (prose c4 agg).
- Ensure your local `.env` sets `IMAGE=nemochonk-spark:nvfp4-vllm` (updated during testing; `.env` is gitignored).

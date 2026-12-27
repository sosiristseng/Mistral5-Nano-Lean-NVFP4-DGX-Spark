# syntax=docker/dockerfile:1
# Standalone multi-stage Dockerfile (no SGLang dependency) for Mistral 5 Nano Lean
# (NemoChonk 95B-A7B NVFP4) on NVIDIA DGX Spark (GB10, sm_121a).
# Uses CUDA devel for building extensions/FlashInfer and CUDA runtime for the final image.

ARG BASE_IMAGE=nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04
ARG RUNTIME_IMAGE=nvidia/cuda:13.2.1-cudnn-runtime-ubuntu24.04
ARG GIT_IMAGE=alpine/git:latest
ARG UV_IMAGE=ghcr.io/astral-sh/uv:latest

# ---------------------------------------------------------------------------
# Stage 1: Clone Mistral's vLLM fork at the pinned commit and apply all patches.
# ---------------------------------------------------------------------------
FROM ${GIT_IMAGE} AS engine-src
ARG FORK_REPO=https://github.com/mistral/Mistral5-NemoChonk-Preview
ARG FORK_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3
WORKDIR /src
COPY patches /patches
RUN git init \
 && git remote add origin "${FORK_REPO}" \
 && ( (git fetch --depth 1 origin "${FORK_COMMIT}" && git checkout -q --detach FETCH_HEAD) \
      || (git fetch origin && git checkout -q --detach "${FORK_COMMIT}") ) \
 && git apply /patches/nemochonk-sm121.diff \
 && git apply /patches/gdp-adaptive-experts.diff \
 && git apply /patches/sparse-experts.diff \
 && git apply /patches/expert-overlap.diff \
 && git apply /patches/prompt-reading.diff \
 && git apply /patches/drafter-shortcut.diff \
 && git apply /patches/decode-router.diff \
 && rm -rf .git /patches

# ---------------------------------------------------------------------------
# Stage 2: Shared CUDA devel + build toolchain base.
# ---------------------------------------------------------------------------
FROM ${BASE_IMAGE} AS cuda-base
ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential \
      ca-certificates \
      curl \
      git \
      libffi8 \
      libgomp1 \
      libnuma1 \
      libssl3t64 \
      ninja-build \
      pkg-config \
      python3 \
      python3-dev \
      zlib1g \
 && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Stage 3: Compile custom SM121a CUDA extensions in parallel with engine-src.
# ---------------------------------------------------------------------------
FROM cuda-base AS ext-builder
COPY q2head /tmp/q2head
COPY moe4 /tmp/moe4
# 2-bit screen + exact FP8 rescore for the output head, and sparse 4-bit decode MoE kernel.
RUN mkdir -p /build/nemo_q2_head /build/nemo_moe4 \
 && cp /tmp/q2head/*.py /build/nemo_q2_head/ \
 && "${CUDA_HOME}/bin/nvcc" -O3 -std=c++17 -arch=sm_121a -shared -Xcompiler -fPIC \
      /tmp/q2head/screen.cu -o /build/nemo_q2_head/screen.so \
 && cp /tmp/moe4/__init__.py /build/nemo_moe4/ \
 && "${CUDA_HOME}/bin/nvcc" -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -shared -Xcompiler -fPIC,-w \
      /tmp/moe4/moe4.cu -o /build/nemo_moe4/libnemo_moe4.so \
 && rm -rf /tmp/q2head /tmp/moe4

FROM ${UV_IMAGE} AS uv-bin

# ---------------------------------------------------------------------------
# Stage 4: Build venv, patched vLLM, and FlashInfer JIT modules.
# ---------------------------------------------------------------------------
FROM cuda-base AS builder
COPY --from=uv-bin /uv /usr/local/bin/uv

ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:${PATH} \
    PYTHONUNBUFFERED=1

RUN uv venv --python python3.12 "${VIRTUAL_ENV}"

# The aarch64 precompiled vLLM wheel pinned by Mistral's model card.
ARG WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2
COPY --from=engine-src /src/requirements /tmp/nemochonk-requirements
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python "${VIRTUAL_ENV}/bin/python" \
      --index https://download.pytorch.org/whl/cu132 --index-strategy unsafe-best-match \
      'torch==2.14.0+cu132' 'torchvision==0.29.2' 'torchaudio==2.11.1' \
 && uv pip install --python "${VIRTUAL_ENV}/bin/python" \
      -r /tmp/nemochonk-requirements/cuda.txt \
      "https://wheels.vllm.ai/${WHEEL_COMMIT}/vllm-0.35.0rc1.dev1031%2Bg5443de9e9-cp311-abi3-manylinux_2_28_aarch64.whl" \
 && rm -rf /tmp/nemochonk-requirements

# Overlay Mistral's patched vLLM Python sources on top of the wheel.
COPY --from=engine-src /src/vllm /tmp/fork-vllm
RUN cp -a /tmp/fork-vllm/. "$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/vllm/" \
 && rm -rf /tmp/fork-vllm

# FlashInfer CUTLASS NVFP4 fused MoE for sm_121a + b12x static decode MoE,
# both patched with Mistral's clamped squared-ReLU activation.
ARG MAX_JOBS=2
ENV TORCH_CUDA_ARCH_LIST=12.1 \
    FLASHINFER_CUDA_ARCH_LIST=12.1a \
    MAX_JOBS=${MAX_JOBS}
COPY scripts/patch-flashinfer.py scripts/patch-flashinfer-b12x.py /tmp/
RUN python /tmp/patch-flashinfer.py \
 && python -c 'from flashinfer.jit.fused_moe import gen_cutlass_fused_moe_sm120_module; gen_cutlass_fused_moe_sm120_module().build(verbose=False)' \
 && python /tmp/patch-flashinfer-b12x.py \
 && rm -f /tmp/patch-flashinfer.py /tmp/patch-flashinfer-b12x.py

# Install compiled custom CUDA extensions from ext-builder.
COPY --from=ext-builder /build/nemo_q2_head /tmp/nemo_q2_head
COPY --from=ext-builder /build/nemo_moe4 /tmp/nemo_moe4
RUN site_pkgs="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" \
 && cp -a /tmp/nemo_q2_head "${site_pkgs}/nemo_q2_head" \
 && cp -a /tmp/nemo_moe4 "${site_pkgs}/nemo_moe4" \
 && rm -rf /tmp/nemo_q2_head /tmp/nemo_moe4

# ---------------------------------------------------------------------------
# Stage 5: Slimmer runtime serving image (CUDA runtime instead of devel).
# ---------------------------------------------------------------------------
FROM ${RUNTIME_IMAGE} AS runtime
ARG RUNTIME_MAX_JOBS=2
ENV DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/opt/venv \
    CUDA_HOME=/usr/local/cuda \
    PATH=/opt/venv/bin:/usr/local/cuda/bin:${PATH} \
    TORCH_CUDA_ARCH_LIST=12.1 \
    FLASHINFER_CUDA_ARCH_LIST=12.1a \
    MAX_JOBS=${RUNTIME_MAX_JOBS} \
    PYTHONUNBUFFERED=1

# gcc/g++ + python3-dev are kept for Triton and on-demand FlashInfer runtime JIT.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates \
      gcc \
      g++ \
      libffi8 \
      libgomp1 \
      libnuma1 \
      libssl3t64 \
      ninja-build \
      python3 \
      python3-dev \
      zlib1g \
 && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv
# Keep /root/.cache/flashinfer as a real directory (not a symlink) so Docker bind-mounting
# STATE_DIR/flashinfer:/root/.cache/flashinfer does not resolve through a symlink and
# rewrite/invalidate build.ninja paths to /opt/flashinfer-cache. Keep /opt/flashinfer-cache
# as an immutable seed for empty compose bind mounts.
COPY --from=builder /root/.cache/flashinfer /root/.cache/flashinfer
COPY --from=builder /root/.cache/flashinfer /opt/flashinfer-cache
COPY --from=builder /usr/local/cuda/lib64/stubs /usr/local/cuda/lib64/stubs

# Wire /usr/local/cuda to the venv's bundled CUDA 13.2 headers/nvcc/nvvm so
# FlashInfer's prebuilt build.ninja stays valid (no rebuild at startup) and
# on-demand runtime JIT still works without the 5.6 GB devel toolkit.
RUN cu13="/opt/venv/lib/python3.12/site-packages/nvidia/cu13" \
 && ln -sfn "${cu13}/include" /usr/local/cuda/include \
 && ln -sfn "${cu13}/bin" /usr/local/cuda/bin \
 && ln -sfn "${cu13}/nvvm" /usr/local/cuda/nvvm \
 && ln -sfn libcudart.so.13 /usr/local/cuda/lib64/libcudart.so \
 && ln -sfn libnvrtc.so.13 /usr/local/cuda/lib64/libnvrtc.so

# Include tuning manifests (plus immutable presets so TRUNK=nvfp4|mixed can switch at runtime).
COPY tuning/fp4-modules.json tuning/fp4-modules-mixed.json tuning/draft-vocab-lean.json /tuning/
COPY tuning/fp4-modules.json tuning/fp4-modules-mixed.json /tuning-presets/

WORKDIR /engine
ENTRYPOINT ["python", "-m", "vllm.entrypoints.cli.main"]

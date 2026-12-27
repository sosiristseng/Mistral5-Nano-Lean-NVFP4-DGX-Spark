#!/usr/bin/env bash
set -euo pipefail

SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-nemochonk}
CONTEXT=${CONTEXT:-1048576}
SEQS=${SEQS:-4}
MEMORY=${MEMORY:-0.75}
PREFILL_CHUNK=${PREFILL_CHUNK:-8192}
KEEP_ROWS=${KEEP_ROWS:-14}
TRUNK=${TRUNK:-nvfp4}
SPARSE_EXPERTS=${SPARSE_EXPERTS:-1}
OVERLAP=${OVERLAP:-1}
FP8_HEAD=${FP8_HEAD:-1}
Q2_HEAD=${Q2_HEAD:-1}
Q2_MARGIN=${Q2_MARGIN:-10}
B12X=${B12X:-1}
MTP=${MTP:-1}
DRAFT_VOCAB=${DRAFT_VOCAB:-1}
DRAFT_SAMPLING=${DRAFT_SAMPLING:-probabilistic}
AUTOTUNE=${AUTOTUNE:-1}
GDP_FAST=${GDP_FAST:-1}
TOPK=${TOPK:-adaptive}
CHAT_CACHE=${CHAT_CACHE:-1}
EXTRA_ARGS=${EXTRA_ARGS:-}

export NEMO_B12X_DECODE="$B12X"
export NEMO_FP8_HEAD="$FP8_HEAD"
export NEMO_CALIBRATE="${NEMO_CALIBRATE:-0}"
export MAX_JOBS="${RUNTIME_MAX_JOBS:-${MAX_JOBS:-2}}"

# Seed persistent /root/.cache/flashinfer bind mount from image prebuilt cache on first run.
if [[ -d /opt/flashinfer-cache && ! -L /root/.cache/flashinfer ]]; then
  if [[ -z $(find /root/.cache/flashinfer -name 'fused_moe_120.so' -print -quit 2>/dev/null) ]]; then
    echo "Seeding /root/.cache/flashinfer from /opt/flashinfer-cache..."
    mkdir -p /root/.cache/flashinfer
    cp -an /opt/flashinfer-cache/. /root/.cache/flashinfer/
  fi
fi

if [[ $SPARSE_EXPERTS == 1 ]]; then
  export NEMO_MOE4=1
  export NEMO_KEEP_ROWS="$KEEP_ROWS"
  export NEMO_MEMORY_CAP="$(python -c 'import sys; print(float(sys.argv[1]) + 0.04)' "$MEMORY")"
  export NEMO_OVERLAP="$OVERLAP"
  export NEMO_OVERLAP_PRIORITY=experts
fi

case "$TRUNK" in
  nvfp4)
    if [[ -f /tuning-presets/fp4-modules.json ]]; then
      cp /tuning-presets/fp4-modules.json /tuning/fp4-modules.json
    fi
    export NEMO_TRUNK=nvfp4
    ;;
  mixed)
    if [[ -f /tuning-presets/fp4-modules-mixed.json ]]; then
      cp /tuning-presets/fp4-modules-mixed.json /tuning/fp4-modules.json
    elif [[ -f /tuning/fp4-modules-mixed.json ]]; then
      cp /tuning/fp4-modules-mixed.json /tuning/fp4-modules.json
    else
      echo "fp4-modules-mixed.json not found in image; rebuild with root Dockerfile for TRUNK=mixed." >&2
      exit 1
    fi
    export NEMO_TRUNK=nvfp4
    ;;
  fp8)
    export NEMO_TRUNK=fp8
    ;;
  *)
    echo "TRUNK must be nvfp4, mixed, or fp8 (got '$TRUNK')" >&2
    exit 1
    ;;
esac

if [[ $Q2_HEAD == 1 && $FP8_HEAD == 1 ]]; then
  q2_file="/state/q2-head-g64-v1.pt"
  if [[ ! -s $q2_file ]]; then
    echo "Building the 2-bit head screen in $q2_file (one time, ~1-2 minutes)..."
    mkdir -p /state
    (
      cd "$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nemo_q2_head"
      python make_q2_head.py /model "$q2_file"
    )
  fi
  ln -sf "$q2_file" /tuning/q2-head-g64-v1.pt
  export NEMO_Q2_HEAD=1
  export NEMO_Q2_MARGIN="$Q2_MARGIN"
fi

if [[ $GDP_FAST == 1 ]]; then
  export VLLM_ML5_FAST_GDP_DECODE=1
  export VLLM_ML5_GDP_DECODE_FUSE_GATES=1
  export VLLM_ML5_GDP_PREFILL_PACK_QK=1
  export VLLM_ML5_GDP_FLA_PREFILL_CHECKPOINT=1
  export VLLM_ML5_GDP_PREFILL_FUSE=1
  export VLLM_ML5_GDP_PREFILL_ZERO_COPY=1
  export VLLM_ML5_GDP_PREFILL_CONV_PACK=1
  export VLLM_PARSER_DROP_INFO_CACHE=1
  export VLLM_ML5_MTP_SLICE_ROWS=1
fi

if [[ $TOPK == adaptive ]]; then
  export VLLM_ML5_MOE_ADAPTIVE_TOPK=1
  export VLLM_ML5_MOE_TOPK_MIN=6
  export VLLM_ML5_MOE_TOPK_CUM_MASS=0.90
  export VLLM_ML5_MOE_ADAPTIVE_EXCLUDE_LAYERS=0,1,27
fi

case "$DRAFT_SAMPLING" in
  probabilistic|greedy) ;;
  *)
    echo "DRAFT_SAMPLING must be probabilistic or greedy (got '$DRAFT_SAMPLING')" >&2
    exit 1
    ;;
esac

args=(
  serve /model
  --host 0.0.0.0
  --port 8000
  --served-model-name "$SERVED_MODEL_NAME"
  --tokenizer-mode mistral
  --config-format mistral
  --load-format mistral
  --reasoning-parser mistral
  --tool-call-parser mistral
  --enable-auto-tool-choice
  --moe-backend flashinfer_cutlass
  --dtype bfloat16
  --max-num-seqs "$SEQS"
  --enable-prompt-tokens-details
  --max-num-batched-tokens "$PREFILL_CHUNK"
  --max-model-len "$CONTEXT"
  --gpu-memory-utilization "$MEMORY"
  --mm-encoder-attn-backend TORCH_SDPA
)

if [[ $AUTOTUNE == 1 ]]; then
  mkdir -p /state/autotune
  export VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=/state/autotune
  args+=(--enable-flashinfer-autotune)
fi

if [[ $CHAT_CACHE == 1 ]]; then
  args+=(
    --prefix-cache-retention-interval None
    --prefix-match-unit 64
    --enable-mamba-shared-prefix-checkpoint
  )
fi

if [[ $MTP != 0 ]]; then
  args+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP,\"draft_sample_method\":\"$DRAFT_SAMPLING\"}")
  if [[ $DRAFT_VOCAB == 1 ]]; then
    export NEMO_DRAFT_VOCAB=/tuning/draft-vocab-lean.json
  fi
fi

if [[ -n $EXTRA_ARGS ]]; then
  read -r -a extra_arr <<< "$EXTRA_ARGS"
  args+=("${extra_arr[@]}")
fi

exec python -m vllm.entrypoints.cli.main "${args[@]}"

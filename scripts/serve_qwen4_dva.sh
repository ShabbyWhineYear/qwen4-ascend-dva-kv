#!/bin/bash
# Universal in-container vLLM launcher for Qwen4-35B-A3B (W4A8 & BF16)
# with Tiered L1 HBM + L2 Host-DRAM DVA Sparse KV Offload on Atlas 800I/T A2 (Ascend 910B1-B4).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PLUGIN_ROOT="${QWEN4_QSA_DVA_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

MODEL_PATH="${QWEN4_MODEL_PATH:-/models/target}"
PORT="${QWEN4_PORT:-8000}"
SERVED_MODEL_NAME="${QWEN4_SERVED_MODEL_NAME:-Qwen4-35B-A3B-w4a8}"
TP_SIZE="${QWEN4_TP_SIZE:-2}"
MAX_MODEL_LEN="${QWEN4_MAX_MODEL_LEN:-1048576}"
MAX_NUM_SEQS="${QWEN4_MAX_NUM_SEQS:-32}"
MAX_NUM_BATCHED_TOKENS="${QWEN4_MAX_NUM_BATCHED_TOKENS:-4096}"
GPU_MEM_UTIL="${QWEN4_GPU_MEM_UTIL:-0.90}"
USE_MTP="${QWEN4_USE_MTP:-1}"
SPECULATIVE_TOKENS="${QWEN4_SPECULATIVE_TOKENS:-3}"
QUANTIZATION="${QWEN4_QUANTIZATION:-ascend}"   # "ascend" for W4A8, "none" for official BF16

# Tiered L1 HBM + L2 Host-DRAM DVA controls
export QWEN4_QSA_DVA_OFFLOAD="${QWEN4_QSA_DVA_OFFLOAD:-1}"
export QWEN4_QSA_DVA_GB="${QWEN4_QSA_DVA_GB:-36}"
export QWEN4_QSA_DVA_HBM_BLOCKS="${QWEN4_QSA_DVA_HBM_BLOCKS:-auto}"
export QWEN4_QSA_DVA_GDN_BLOCKS="${QWEN4_QSA_DVA_GDN_BLOCKS:-384}"
export QWEN4_QSA_DVA_SCRATCH_ROWS="${QWEN4_QSA_DVA_SCRATCH_ROWS:-128}"
export QWEN4_QSA_DVA_KV_MEMORY_BYTES="${QWEN4_QSA_DVA_KV_MEMORY_BYTES:-auto}"

export HCCL_IF_IP="${HCCL_IF_IP:-$(hostname -I | awk '{print $1}')}"
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-4800}"

detect_hbm_gib() {
  local mb=""
  if command -v npu-smi >/dev/null 2>&1; then
    mb="$(npu-smi info 2>/dev/null | grep -oE '/\s*[0-9]{5}' | tr -dc '0-9\n' | head -n 1 || true)"
  fi
  if [[ -n "${mb}" && "${mb}" -gt 48000 ]]; then
    echo "64"
  elif [[ -n "${mb}" && "${mb}" -gt 20000 ]]; then
    echo "32"
  else
    echo "32"
  fi
}

if [[ "${QWEN4_QSA_DVA_OFFLOAD}" == "1" ]]; then
  export PYTHONPATH="${PLUGIN_ROOT}:${PYTHONPATH:-}"
  # Ensure hooks & pure-C MemFabric shim are wired (idempotent, ~0.2s)
  python3 "${PLUGIN_ROOT}/scripts/install_hooks.py"

  # Resolve "auto" L1 HBM tier & KV memory budget based on card HBM (32GB vs 64GB), TP, and quant mode
  HBM_GIB="$(detect_hbm_gib)"
  if [[ "${QWEN4_QSA_DVA_HBM_BLOCKS}" == "auto" ]]; then
    if [[ "${HBM_GIB}" == "32" ]]; then
      if [[ "${QUANTIZATION}" != "none" ]]; then
        if [[ "${TP_SIZE}" -le 2 ]]; then
          QWEN4_QSA_DVA_HBM_BLOCKS=320      # ~3.87 GiB/card (~369K tok L1 HBM + ~1.5 GiB peak margin)
          [[ "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}" == "auto" ]] && QWEN4_QSA_DVA_KV_MEMORY_BYTES=12348030976  # 11.5 GiB
        else
          QWEN4_QSA_DVA_HBM_BLOCKS=720      # ~8.70 GiB/card (~829K tok L1 HBM on 4x32GB W4A8)
          [[ "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}" == "auto" ]] && QWEN4_QSA_DVA_KV_MEMORY_BYTES=17179869184  # 16.0 GiB
        fi
      else
        # 4x32GB Official BF16: weights ~18.7 GiB/card -> use pure L2 DVA to unlock 1M & 3M+ KV!
        QWEN4_QSA_DVA_HBM_BLOCKS=0
        QWEN4_QSA_DVA_GDN_BLOCKS="${QWEN4_QSA_DVA_GDN_BLOCKS:-256}"
        [[ "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}" == "auto" ]] && QWEN4_QSA_DVA_KV_MEMORY_BYTES=""
      fi
    else
      # 64GB Ascend 910B1 / 910B2 / 910B2C / 910B3 / 910B4-1 (Atlas 800T/I A2 64GB)
      if [[ "${QUANTIZATION}" != "none" ]]; then
        if [[ "${TP_SIZE}" -eq 1 ]]; then
          QWEN4_QSA_DVA_HBM_BLOCKS=640      # ~15.4 GiB (H_kv=2, ~737K tok L1 HBM on 1x64GB W4A8)
          [[ "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}" == "auto" ]] && QWEN4_QSA_DVA_KV_MEMORY_BYTES=30064771072  # 28.0 GiB
        elif [[ "${TP_SIZE}" -eq 2 ]]; then
          QWEN4_QSA_DVA_HBM_BLOCKS=1800     # ~21.8 GiB/card (~2.07M tok L1 HBM on 2x64GB W4A8!)
          [[ "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}" == "auto" ]] && QWEN4_QSA_DVA_KV_MEMORY_BYTES=38654705664  # 36.0 GiB
        else
          QWEN4_QSA_DVA_HBM_BLOCKS=2400
          [[ "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}" == "auto" ]] && QWEN4_QSA_DVA_KV_MEMORY_BYTES=""
        fi
      else
        if [[ "${TP_SIZE}" -eq 2 ]]; then
          QWEN4_QSA_DVA_HBM_BLOCKS=800      # ~9.7 GiB/card (~922K tok L1 HBM on 2x64GB BF16)
          [[ "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}" == "auto" ]] && QWEN4_QSA_DVA_KV_MEMORY_BYTES=21474836480  # 20.0 GiB
        else
          QWEN4_QSA_DVA_HBM_BLOCKS=1600
          [[ "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}" == "auto" ]] && QWEN4_QSA_DVA_KV_MEMORY_BYTES=""
        fi
      fi
    fi
  fi
  if [[ "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}" == "auto" ]]; then
    QWEN4_QSA_DVA_KV_MEMORY_BYTES=""
  fi
  export QWEN4_QSA_DVA_HBM_BLOCKS QWEN4_QSA_DVA_GDN_BLOCKS QWEN4_QSA_DVA_KV_MEMORY_BYTES
  echo "[serve_qwen4_dva] Detected ${HBM_GIB}GB/card, TP=${TP_SIZE}, quant=${QUANTIZATION} -> L1 HBM_BLOCKS=${QWEN4_QSA_DVA_HBM_BLOCKS}, L2 DVA=${QWEN4_QSA_DVA_GB}GB/card, GDN_BLOCKS=${QWEN4_QSA_DVA_GDN_BLOCKS}, KV_BYTES=${QWEN4_QSA_DVA_KV_MEMORY_BYTES:-profiling}"
fi

read -r -a SERVED_NAME_ARGS <<< "${SERVED_MODEL_NAME}"

extra_args=()
if [[ "${QUANTIZATION}" != "none" && -n "${QUANTIZATION}" ]]; then
  extra_args+=(--quantization "${QUANTIZATION}")
fi
if [[ "${TP_SIZE}" -gt 1 ]]; then
  extra_args+=(--enable-expert-parallel)
fi
if [[ "${USE_MTP}" == "1" ]]; then
  spec_cfg=$(printf '{"method":"mtp","num_speculative_tokens":%s}' "${SPECULATIVE_TOKENS}")
  extra_args+=(--speculative-config "${spec_cfg}")
fi

# Normalize standard 7-tier OpenAI/Anthropic ReasoningEffort values to Qwen4 native 4-tier scale
# (off / low / high / xhigh). Leave "none" unmapped here so vLLM sets enable_thinking=False
# and Qwen4Renderer maps "none" -> "off" cleanly without triggering conflict thinking settings.
DEFAULT_REASONING_EFFORT_MAP='{"minimal":"low","medium":"high","max":"xhigh"}'
QWEN4_REASONING_EFFORT_MAP="${QWEN4_REASONING_EFFORT_MAP-$DEFAULT_REASONING_EFFORT_MAP}"
if [[ -n "${QWEN4_REASONING_EFFORT_MAP}" ]]; then
  extra_args+=(--reasoning-effort-map "${QWEN4_REASONING_EFFORT_MAP}")
fi

mem_args=(--gpu-memory-utilization "${GPU_MEM_UTIL}")
if [[ "${QWEN4_QSA_DVA_OFFLOAD}" == "1" ]]; then
  if [[ "${QWEN4_QSA_DVA_HBM_BLOCKS:-0}" -gt 0 && -n "${QWEN4_QSA_DVA_KV_MEMORY_BYTES:-}" ]]; then
    mem_args+=(--kv-cache-memory-bytes "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}")
  fi
elif [[ -n "${QWEN4_KV_CACHE_MEMORY_BYTES:-}" ]]; then
  mem_args+=(--kv-cache-memory-bytes "${QWEN4_KV_CACHE_MEMORY_BYTES}")
fi

exec vllm serve "${MODEL_PATH}" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --served-model-name "${SERVED_NAME_ARGS[@]}" \
  --trust-remote-code \
  --tensor-parallel-size "${TP_SIZE}" \
  --data-parallel-size 1 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
  "${mem_args[@]}" \
  --override-generation-config '{"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,"presence_penalty":0.0,"repetition_penalty":1.0}' \
  --enable-prefix-caching \
  --mamba-cache-mode align \
  --async-scheduling \
  --allowed-local-media-path / \
  --mm-encoder-tp-mode data \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_cpu_binding":true,"enable_shared_expert_dp":true,"enable_fused_mc2":0,"enable_flashcomm1":true,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"fuse_norm_quant":false,"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}' \
  "${extra_args[@]}"

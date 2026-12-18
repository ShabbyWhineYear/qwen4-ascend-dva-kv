#!/bin/bash
# Universal in-container vLLM launcher for Qwen4-35B-A3B (W4A8 / W4A8+W8A8-GDN / BF16)
# with v3 Tiered L1-HBM + L2-Host-DRAM DVA Sparse KV Offload, DFlash2 & GDN RecoverSSM
# on Atlas 800I/T A2 (910B1-B4).
#
# Presets (QWEN4_PRESET):
#   balanced (default): Pure BF16 KV (kv_mode=0, 100% bit-exact) + MTP-3 (v1 backward-compatible)
#   extreme           : Champion v4 — HYB_K4V4 (kv_mode=6: Zero-Copy BF16 L1 270K + WHT-32 4-bit L2 3.20x)
#                       + GDN RecoverSSM (--use-replayssm) + Pure-Cube WY-Gram verify + Dual-Track Align
#                       + Chunked 1024-tok ACLGraph GBSA (C=128 full running!) + BF16 GDN SSM
#                       + GDN[512] + PLE[512] + DraftSWA[1024] + batch=8192 + max_num_seqs=128
#                       + DFlash2-7 (when QWEN4_DFLASH_PATH is set)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PLUGIN_ROOT="${QWEN4_QSA_DVA_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

# Ensure custom OPP paths for fla_npu (GDN causal_conv1d) and vllm_ascend (qsa_union_inputs)
if [[ -z "${ASCEND_CUSTOM_OPP_PATH:-}" ]]; then
  _FLA_OPP="$(TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c 'import os, importlib.util; s=importlib.util.find_spec("fla_npu"); print(os.path.join(os.path.dirname(s.origin), "opp", "vendors", "fla_npu_transformer")) if s and s.origin else print("")' 2>/dev/null || true)"
  _VA_OPP="$(TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c 'import os, importlib.util; s=importlib.util.find_spec("vllm_ascend"); print(os.path.join(os.path.dirname(s.origin), "_cann_ops_custom", "vendors", "custom_transformer")) if s and s.origin else print("")' 2>/dev/null || true)"
  _OPP_LIST=()
  [[ -n "${_FLA_OPP}" && -d "${_FLA_OPP}" ]] && _OPP_LIST+=("${_FLA_OPP}")
  [[ -n "${_VA_OPP}" && -d "${_VA_OPP}" ]] && _OPP_LIST+=("${_VA_OPP}")
  if [[ "${#_OPP_LIST[@]}" -gt 0 ]]; then
    export ASCEND_CUSTOM_OPP_PATH="$(IFS=:; echo "${_OPP_LIST[*]}")"
  fi
fi

PRESET="${QWEN4_PRESET:-balanced}"
MODEL_PATH="${QWEN4_MODEL_PATH:-/models/target}"
DFLASH_PATH="${QWEN4_DFLASH_PATH:-}"
PORT="${QWEN4_PORT:-8000}"
SERVED_MODEL_NAME="${QWEN4_SERVED_MODEL_NAME:-Qwen4-35B-A3B-w4a8}"
TP_SIZE="${QWEN4_TP_SIZE:-2}"
MAX_MODEL_LEN="${QWEN4_MAX_MODEL_LEN:-1048576}"
QUANTIZATION="${QWEN4_QUANTIZATION:-ascend}"   # "ascend" for W4A8, "none" for official BF16
# Cap per-image pixels to 2M (~1448x1448, 2048 vision tokens) by default to prevent
# ViT OOM during high-res / concurrent multimodal requests (set 0 to use model default 16.7M).
MM_MAX_PIXELS="${QWEN4_MM_MAX_PIXELS:-2097152}"
MM_MIN_PIXELS="${QWEN4_MM_MIN_PIXELS:-65536}"
export QWEN4_MM_ENCODER_CACHE_TOKENS="${QWEN4_MM_ENCODER_CACHE_TOKENS:-32768}"

if [[ "${PRESET}" == "extreme" ]]; then
  MAX_NUM_SEQS="${QWEN4_MAX_NUM_SEQS:-128}"
  MAX_NUM_BATCHED_TOKENS="${QWEN4_MAX_NUM_BATCHED_TOKENS:-8192}"
  GPU_MEM_UTIL="${QWEN4_GPU_MEM_UTIL:-0.92}"
  MAMBA_SSM_DTYPE="${QWEN4_MAMBA_SSM_DTYPE:-bfloat16}"
  USE_REPLAYSSM="${QWEN4_USE_REPLAYSSM:-1}"
  export ASCEND_RECOVERSSM_CUBE_WY="${ASCEND_RECOVERSSM_CUBE_WY:-1}"
  export QWEN4_QSA_KV_MODE="${QWEN4_QSA_KV_MODE:-6}"
  export QWEN4_QSA_DVA_GDN_BLOCKS="${QWEN4_QSA_DVA_GDN_BLOCKS:-$([[ "${USE_REPLAYSSM}" == "1" ]] && echo 512 || echo 864)}"
  export QWEN4_QSA_DVA_PLE_BLOCKS="${QWEN4_QSA_DVA_PLE_BLOCKS:-512}"
  export QWEN4_QSA_DVA_DRAFT_BLOCKS="${QWEN4_QSA_DVA_DRAFT_BLOCKS:-2304}"
  export QWEN4_QSA_DVA_SCRATCH_ROWS="${QWEN4_QSA_DVA_SCRATCH_ROWS:-256}"
  export QWEN4_QSA_DVA_SCRATCH_MB="${QWEN4_QSA_DVA_SCRATCH_MB:-640}"
  CUDAGRAPH_SIZES="${QWEN4_CUDAGRAPH_SIZES:-[1,2,4,8,16,32,64,128,256,384,512,768,1024]}"
  if [[ -n "${DFLASH_PATH}" && -d "${DFLASH_PATH}" ]]; then
    SPEC_MODE="${QWEN4_SPEC_MODE:-dflash}"
    SPECULATIVE_TOKENS="${QWEN4_SPECULATIVE_TOKENS:-7}"
  else
    SPEC_MODE="${QWEN4_SPEC_MODE:-mtp}"
    SPECULATIVE_TOKENS="${QWEN4_SPECULATIVE_TOKENS:-3}"
  fi
else
  MAX_NUM_SEQS="${QWEN4_MAX_NUM_SEQS:-32}"
  MAX_NUM_BATCHED_TOKENS="${QWEN4_MAX_NUM_BATCHED_TOKENS:-4096}"
  GPU_MEM_UTIL="${QWEN4_GPU_MEM_UTIL:-0.90}"
  MAMBA_SSM_DTYPE="${QWEN4_MAMBA_SSM_DTYPE:-auto}"
  USE_REPLAYSSM="${QWEN4_USE_REPLAYSSM:-0}"
  export QWEN4_QSA_KV_MODE="${QWEN4_QSA_KV_MODE:-0}"
  export QWEN4_QSA_DVA_GDN_BLOCKS="${QWEN4_QSA_DVA_GDN_BLOCKS:-384}"
  export QWEN4_QSA_DVA_PLE_BLOCKS="${QWEN4_QSA_DVA_PLE_BLOCKS:-1024}"
  export QWEN4_QSA_DVA_DRAFT_BLOCKS="${QWEN4_QSA_DVA_DRAFT_BLOCKS:-1536}"
  export QWEN4_QSA_DVA_SCRATCH_ROWS="${QWEN4_QSA_DVA_SCRATCH_ROWS:-256}"
  CUDAGRAPH_SIZES="${QWEN4_CUDAGRAPH_SIZES:-}"
  USE_MTP="${QWEN4_USE_MTP:-1}"
  if [[ -n "${QWEN4_SPEC_MODE:-}" ]]; then
    SPEC_MODE="${QWEN4_SPEC_MODE}"
  elif [[ -n "${DFLASH_PATH}" && -d "${DFLASH_PATH}" ]]; then
    SPEC_MODE="dflash"
  elif [[ "${USE_MTP}" == "1" ]]; then
    SPEC_MODE="mtp"
  else
    SPEC_MODE="none"
  fi
  SPECULATIVE_TOKENS="${QWEN4_SPECULATIVE_TOKENS:-$([[ "${SPEC_MODE}" == "dflash" ]] && echo 7 || echo 3)}"
fi

# Tiered L1 HBM + L2 Host-DRAM DVA controls
export QWEN4_QSA_DVA_OFFLOAD="${QWEN4_QSA_DVA_OFFLOAD:-1}"
export QWEN4_QSA_DVA_GB="${QWEN4_QSA_DVA_GB:-36}"
export QWEN4_QSA_DVA_HBM_BLOCKS="${QWEN4_QSA_DVA_HBM_BLOCKS:-auto}"
export QWEN4_QSA_DVA_KV_MEMORY_BYTES="${QWEN4_QSA_DVA_KV_MEMORY_BYTES:-auto}"

export VLLM_USE_V2_MODEL_RUNNER="${VLLM_USE_V2_MODEL_RUNNER:-1}"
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
  # Ensure framework patches, plugin hooks & pure-C MemFabric shim are wired (idempotent, ~0.2s)
  python3 "${PLUGIN_ROOT}/scripts/install_hooks.py"

  HBM_GIB="$(detect_hbm_gib)"
  if [[ "${QWEN4_QSA_DVA_HBM_BLOCKS}" == "auto" ]]; then
    if [[ "${PRESET}" == "extreme" ]]; then
      if [[ "${HBM_GIB}" == "32" ]]; then
        if [[ "${QUANTIZATION}" != "none" && "${TP_SIZE}" -le 2 ]]; then
          if [[ "${USE_REPLAYSSM}" == "1" ]]; then
            # Production-verified multimodal-safe defaults on 2x32GB (~3.2-5.2 GiB free HBM headroom,
            # 24x concurrent 3000x4000 images zero OOM, ~2.38M KV pool / 1.48x 1M context, 128 seqs).
            # Text-only peak benchmarks can explicitly override: HBM_BLOCKS=352 KV_MEMORY_BYTES=11811160064
            QWEN4_QSA_DVA_HBM_BLOCKS=192    # 1.41 GiB/card (~147K zero-copy BF16 L1 + ~2.23M L2 WHT-4b)
            [[ "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}" == "auto" ]] && QWEN4_QSA_DVA_KV_MEMORY_BYTES=8053063680   # 7.5 GiB
          else
            QWEN4_QSA_DVA_HBM_BLOCKS=192    # 1.41 GiB/card (~147K zero-copy BF16 L1)
            [[ "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}" == "auto" ]] && QWEN4_QSA_DVA_KV_MEMORY_BYTES=9663676416   # 9.0 GiB
          fi
        elif [[ "${QUANTIZATION}" != "none" ]]; then
          QWEN4_QSA_DVA_HBM_BLOCKS=768
          [[ "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}" == "auto" ]] && QWEN4_QSA_DVA_KV_MEMORY_BYTES=17179869184  # 16.0 GiB
        else
          QWEN4_QSA_DVA_HBM_BLOCKS=0
          [[ "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}" == "auto" ]] && QWEN4_QSA_DVA_KV_MEMORY_BYTES=""
        fi
      else
        if [[ "${QUANTIZATION}" != "none" && "${TP_SIZE}" -eq 2 ]]; then
          QWEN4_QSA_DVA_HBM_BLOCKS=1536     # ~1.18M zero-copy BF16 L1 on 2x64GB!
          [[ "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}" == "auto" ]] && QWEN4_QSA_DVA_KV_MEMORY_BYTES=38654705664  # 36.0 GiB
        else
          QWEN4_QSA_DVA_HBM_BLOCKS=512
          [[ "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}" == "auto" ]] && QWEN4_QSA_DVA_KV_MEMORY_BYTES=""
        fi
      fi
    else
      if [[ "${HBM_GIB}" == "32" ]]; then
        if [[ "${QUANTIZATION}" != "none" ]]; then
          if [[ "${TP_SIZE}" -le 2 ]]; then
            # Reserve ~3.0+ GiB HBM headroom for multimodal ViT bursts (~3.57M total BF16 KV).
            # Text-only users can still pass HBM_BLOCKS=360 KV_MEMORY_BYTES=12884901888 for max 3.74M.
            QWEN4_QSA_DVA_HBM_BLOCKS=200
            [[ "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}" == "auto" ]] && QWEN4_QSA_DVA_KV_MEMORY_BYTES=10737418240  # 10.0 GiB
          else
            QWEN4_QSA_DVA_HBM_BLOCKS=720
            [[ "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}" == "auto" ]] && QWEN4_QSA_DVA_KV_MEMORY_BYTES=17179869184  # 16.0 GiB
          fi
        else
          QWEN4_QSA_DVA_HBM_BLOCKS=0
          QWEN4_QSA_DVA_GDN_BLOCKS="${QWEN4_QSA_DVA_GDN_BLOCKS:-256}"
          [[ "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}" == "auto" ]] && QWEN4_QSA_DVA_KV_MEMORY_BYTES=""
        fi
      else
        if [[ "${QUANTIZATION}" != "none" ]]; then
          if [[ "${TP_SIZE}" -eq 1 ]]; then
            QWEN4_QSA_DVA_HBM_BLOCKS=640
            [[ "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}" == "auto" ]] && QWEN4_QSA_DVA_KV_MEMORY_BYTES=30064771072
          elif [[ "${TP_SIZE}" -eq 2 ]]; then
            QWEN4_QSA_DVA_HBM_BLOCKS=1800
            [[ "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}" == "auto" ]] && QWEN4_QSA_DVA_KV_MEMORY_BYTES=38654705664
          else
            QWEN4_QSA_DVA_HBM_BLOCKS=2400
            [[ "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}" == "auto" ]] && QWEN4_QSA_DVA_KV_MEMORY_BYTES=""
          fi
        else
          if [[ "${TP_SIZE}" -eq 2 ]]; then
            QWEN4_QSA_DVA_HBM_BLOCKS=800
            [[ "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}" == "auto" ]] && QWEN4_QSA_DVA_KV_MEMORY_BYTES=21474836480
          else
            QWEN4_QSA_DVA_HBM_BLOCKS=1600
            [[ "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}" == "auto" ]] && QWEN4_QSA_DVA_KV_MEMORY_BYTES=""
          fi
        fi
      fi
    fi
  fi
  if [[ "${QWEN4_QSA_DVA_KV_MEMORY_BYTES}" == "auto" ]]; then
    QWEN4_QSA_DVA_KV_MEMORY_BYTES=""
  fi
  export QWEN4_QSA_DVA_HBM_BLOCKS QWEN4_QSA_DVA_GDN_BLOCKS QWEN4_QSA_DVA_KV_MEMORY_BYTES
  echo "[serve_qwen4_dva] preset=${PRESET}, ${HBM_GIB}GB/card, TP=${TP_SIZE}, quant=${QUANTIZATION}, kv_mode=${QWEN4_QSA_KV_MODE}, spec=${SPEC_MODE}:${SPECULATIVE_TOKENS}, replayssm=${USE_REPLAYSSM}, ssm=${MAMBA_SSM_DTYPE} -> L1=${QWEN4_QSA_DVA_HBM_BLOCKS}, L2=${QWEN4_QSA_DVA_GB}GB/card, GDN=${QWEN4_QSA_DVA_GDN_BLOCKS}, scratch=${QWEN4_QSA_DVA_SCRATCH_ROWS}, KV_BYTES=${QWEN4_QSA_DVA_KV_MEMORY_BYTES:-profiling}"
fi

read -r -a SERVED_NAME_ARGS <<< "${SERVED_MODEL_NAME}"

extra_args=()
if [[ "${QUANTIZATION}" != "none" && -n "${QUANTIZATION}" ]]; then
  extra_args+=(--quantization "${QUANTIZATION}")
fi
if [[ "${TP_SIZE}" -gt 1 ]]; then
  extra_args+=(--enable-expert-parallel)
fi
if [[ "${SPEC_MODE}" == "dflash" ]]; then
  if [[ -z "${DFLASH_PATH}" || ! -d "${DFLASH_PATH}" ]]; then
    echo "[serve_qwen4_dva] ERROR: SPEC_MODE=dflash requires QWEN4_DFLASH_PATH pointing to Qwen4-35B-A3B-Dflash2" >&2
    exit 1
  fi
  spec_cfg=$(printf '{"method":"dflash","model":"%s","num_speculative_tokens":%s}' "${DFLASH_PATH}" "${SPECULATIVE_TOKENS}")
  extra_args+=(--speculative-config "${spec_cfg}")
elif [[ "${SPEC_MODE}" == "mtp" ]]; then
  spec_cfg=$(printf '{"method":"mtp","num_speculative_tokens":%s}' "${SPECULATIVE_TOKENS}")
  extra_args+=(--speculative-config "${spec_cfg}")
fi
if [[ "${USE_REPLAYSSM}" == "1" && "${SPEC_MODE}" != "none" ]]; then
  extra_args+=(--use-replayssm)
fi
if [[ -n "${MAMBA_SSM_DTYPE}" && "${MAMBA_SSM_DTYPE}" != "auto" ]]; then
  extra_args+=(--mamba-ssm-cache-dtype "${MAMBA_SSM_DTYPE}")
fi

DEFAULT_REASONING_EFFORT_MAP='{"minimal":"low","medium":"high","max":"xhigh"}'
QWEN4_REASONING_EFFORT_MAP="${QWEN4_REASONING_EFFORT_MAP-$DEFAULT_REASONING_EFFORT_MAP}"
if [[ -n "${QWEN4_REASONING_EFFORT_MAP}" ]]; then
  extra_args+=(--reasoning-effort-map "${QWEN4_REASONING_EFFORT_MAP}")
fi
if [[ -n "${MM_MAX_PIXELS}" && "${MM_MAX_PIXELS}" != "0" ]]; then
  mm_proc_kwargs=$(printf '{"size":{"longest_edge":%s,"shortest_edge":%s}}' "${MM_MAX_PIXELS}" "${MM_MIN_PIXELS}")
  extra_args+=(--mm-processor-kwargs "${mm_proc_kwargs}")
fi

# Prefix caching with mamba_cache_mode=align + --use-replayssm currently corrupts GDN/PLE state
# when decoding crosses a 768-token block boundary; default prefix caching OFF when USE_REPLAYSSM=1.
ENABLE_PREFIX_CACHING="${QWEN4_ENABLE_PREFIX_CACHING:-$([[ "${USE_REPLAYSSM}" == "1" ]] && echo 0 || echo 1)}"
if [[ "${ENABLE_PREFIX_CACHING}" == "1" ]]; then
  prefix_args=(--enable-prefix-caching --mamba-cache-mode align)
else
  prefix_args=(--no-enable-prefix-caching --mamba-cache-mode none)
fi

if [[ -n "${CUDAGRAPH_SIZES}" ]]; then
  COMPILATION_CFG=$(printf '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":%s}' "${CUDAGRAPH_SIZES}")
else
  COMPILATION_CFG='{"cudagraph_mode":"FULL_DECODE_ONLY"}'
fi

ENABLE_CPU_BINDING="${QWEN4_ENABLE_CPU_BINDING:-$([[ "${PRESET}" == "extreme" ]] && echo false || echo true)}"
ADDITIONAL_CFG=$(printf '{"enable_cpu_binding":%s,"enable_shared_expert_dp":true,"enable_fused_mc2":0,"enable_flashcomm1":true,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"fuse_norm_quant":false,"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}' "${ENABLE_CPU_BINDING}")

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
  "${prefix_args[@]}" \
  --async-scheduling \
  --allowed-local-media-path / \
  --mm-encoder-tp-mode data \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
  --compilation-config "${COMPILATION_CFG}" \
  --additional-config "${ADDITIONAL_CFG}" \
  "${extra_args[@]}"

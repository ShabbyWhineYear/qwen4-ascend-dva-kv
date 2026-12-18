#!/bin/bash
# One-click Docker host launcher for Qwen4-35B-A3B (W4A8 / W4A8-Opt / BF16) with
# v3 Tiered L1-HBM + L2-Host-DRAM DVA Sparse KV Offload, DFlash2 & GDN RecoverSSM
# on Atlas 800I/T A2 (910B1-B4).
#
# Quick start — Balanced (Pure BF16 bit-exact KV + MTP-3, 3.74M KV pool):
#   MODEL_DIR=/data/models/Qwen4-35B-A3B-w4a8 bash scripts/start_docker.sh
#
# Quick start — Extreme Champion v4 (HYB_K4V4 + DFlash2-7 + GDN RecoverSSM + Pure-Cube WY-Gram
#   + 1024-tok ACLGraph -> 1,372.9 tok/s @ C=128, 262K 8,682 tok/s, 6.03M KV / 270K L1 HBM!):
#   PRESET=extreme \
#   MODEL_DIR=/data/models/Qwen4-35B-A3B-w4a8-opt \
#   DFLASH_DIR=/data/models/Qwen4-35B-A3B-Dflash2 \
#   bash scripts/start_docker.sh
#
# Key environment overrides:
#   IMAGE=docker.cnb.cool/shabbywhineyear/buddhahouse/vllm-ascend:v0.34.0rc1-qwen4moe-dva-v3
#   PRESET=balanced|extreme      # "balanced" (default, bit-exact BF16+MTP-3) or "extreme" (Champion v4)
#   NPU_DEVICES=0,1              # 2x 32GB (default), or 0 (1x 64GB), or 0,1,2,3 (4x 32GB/64GB)
#   PORT=8000
#   KV_MODE=0..6                 # 0=BF16, 1=INT8, 2=K8V4_TQ, 3=K4V4_TQ, 4=HYB_INT8, 5=HYB_K8V4, 6=HYB_K4V4
#   SPEC_MODE=mtp|dflash|none    # Speculative decoding method
#   USE_REPLAYSSM=0|1            # GDN RecoverSSM (--use-replayssm; default 1 in extreme, 0 in balanced)
#   RECOVERSSM_CUBE_WY=0|1       # Ascend A2/A3 Pure-Cube WY-Gram verify fast path (default 1)
#   DFLASH_DIR=/path/to/Dflash2  # Optional RadixArk/Qwen4-35B-A3B-Dflash2 directory
#   MAMBA_SSM_DTYPE=auto|bfloat16
#   DVA_OFFLOAD=1                # Set to 0 to disable DVA and run pure HBM
#   DVA_GB=36                    # Host DRAM DVA budget per card (GiB; 24 is plenty for HYB_K4V4 6.03M!)
#   HBM_BLOCKS=auto              # L1 HBM hot KV blocks ("auto": multimodal-safe 192/7.5GiB in extreme, 200/10GiB in balanced on 2x32GB)
#   MM_MAX_PIXELS=2097152        # Cap per-image longest_edge pixels (~1448x1448, 2048 vision tokens) to prevent ViT OOM; set 0 for model default 16.7M
#   MM_ENCODER_CACHE_TOKENS=32768 # Decoupled multimodal encoder cache budget (tokens; keeps per-step ViT compute at 8192 for zero extra peak HBM)
#   ENABLE_PREFIX_CACHING=0|1    # Defaults to 0 when USE_REPLAYSSM=1 (avoids 768-tok align boundary corruption), 1 otherwise
#   GDN_BLOCKS=384|512|864       # Bounded GDN HBM blocks (512 supports 128+ running reqs with RecoverSSM!)
#   AUTO_SETUP_HUGEPAGES=1       # Auto-provision 2MB kernel HugePages when running as root
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PLUGIN_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

IMAGE="${IMAGE:-docker.cnb.cool/shabbywhineyear/buddhahouse/vllm-ascend:v0.34.0rc1-qwen4moe-dva-v3}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4_35b_a3b_dva}"
PRESET="${PRESET:-balanced}"
MODEL_DIR="${MODEL_DIR:-/data/models/Qwen4-35B-A3B-w4a8}"
DFLASH_DIR="${DFLASH_DIR:-}"
PORT="${PORT:-8000}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen4-35B-A3B-w4a8}"
NPU_DEVICES="${NPU_DEVICES:-0,1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
QUANTIZATION="${QUANTIZATION:-ascend}"
MM_MAX_PIXELS="${MM_MAX_PIXELS:-2097152}"
MM_MIN_PIXELS="${MM_MIN_PIXELS:-65536}"
DVA_OFFLOAD="${DVA_OFFLOAD:-1}"
DVA_GB="${DVA_GB:-36}"
HBM_BLOCKS="${HBM_BLOCKS:-auto}"
KV_MEMORY_BYTES="${KV_MEMORY_BYTES:-auto}"
AUTO_SETUP_HUGEPAGES="${AUTO_SETUP_HUGEPAGES:-1}"
USE_PRIVILEGED="${USE_PRIVILEGED:-0}"

if [[ ! -d "${MODEL_DIR}" ]]; then
  echo "[start_docker] ERROR: MODEL_DIR does not exist: ${MODEL_DIR}" >&2
  exit 1
fi
if [[ -n "${DFLASH_DIR}" && ! -d "${DFLASH_DIR}" ]]; then
  echo "[start_docker] ERROR: DFLASH_DIR does not exist: ${DFLASH_DIR}" >&2
  exit 1
fi

IFS=',' read -r -a DEV_ARR <<< "${NPU_DEVICES}"
TP_SIZE="${TP_SIZE:-${#DEV_ARR[@]}}"

# Host 2MB HugePages check (required for MemFabric Host-DRAM DVA mapping)
if [[ "${DVA_OFFLOAD}" == "1" ]]; then
  need_gib=$(( DVA_GB * TP_SIZE + 2 ))
  need_pages=$(( need_gib * 512 ))
  cur_pages="$(cat /proc/sys/vm/nr_hugepages 2>/dev/null || echo 0)"
  free_pages="$(awk '/^HugePages_Free:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)"
  if (( free_pages < need_pages - 512 && cur_pages < need_pages )); then
    if [[ "${AUTO_SETUP_HUGEPAGES}" == "1" && "$(id -u)" -eq 0 ]]; then
      echo "[start_docker] Provisioning ${need_pages} x 2MB HugePages (~${need_gib} GiB) for QSA Host-DRAM DVA..."
      echo 1 > /proc/sys/vm/compact_memory 2>/dev/null || true
      sysctl -w "vm.nr_hugepages=${need_pages}"
      actual_pages="$(cat /proc/sys/vm/nr_hugepages)"
      if (( actual_pages < need_pages )); then
        echo "[start_docker] WARNING: Kernel only allocated ${actual_pages}/${need_pages} HugePages (memory fragmentation or insufficient free RAM)." >&2
        echo "[start_docker] Tip: Lower DVA_GB (e.g. DVA_GB=20; HYB_K4V4 only needs ~17.1 GiB/card for 5.88M tokens!)." >&2
      fi
    else
      echo "[start_docker] ERROR: Insufficient 2MB HugePages (current=${cur_pages}, free=${free_pages}, required=${need_pages} = ~${need_gib} GiB)." >&2
      echo "[start_docker] Run as root on host first:" >&2
      echo "  sudo sysctl -w vm.nr_hugepages=${need_pages}" >&2
      exit 1
    fi
  fi
fi

DEV_ARGS=()
for d in "${DEV_ARR[@]}"; do
  DEV_ARGS+=(--device "/dev/davinci${d}")
done
DEV_ARGS+=(
  --device /dev/davinci_manager
  --device /dev/devmm_svm
  --device /dev/hisi_hdc
)

SEC_ARGS=(--security-opt seccomp=unconfined --cap-add=IPC_LOCK --cap-add=SYS_RESOURCE)
VISIBLE_DEVS="$(seq -s, 0 $(( TP_SIZE - 1 )))"
if [[ "${USE_PRIVILEGED}" == "1" ]]; then
  SEC_ARGS=(--privileged)
  VISIBLE_DEVS="${NPU_DEVICES}"
fi

MOUNT_EXTRA=()
if [[ -n "${DFLASH_DIR}" ]]; then
  MOUNT_EXTRA+=(-v "${DFLASH_DIR}:/models/dflash:ro" --env QWEN4_DFLASH_PATH=/models/dflash)
fi
if [[ -f "${PLUGIN_ROOT}/qsa_dva_plugin.py" && "${USE_HOST_PLUGIN:-0}" == "1" ]]; then
  MOUNT_EXTRA+=(-v "${PLUGIN_ROOT}:/opt/qsa_dva")
else
  # Automatically overlay updated host scripts/plugin so fixes take effect without re-pulling the image.
  if [[ -f "${SCRIPT_DIR}/serve_qwen4_dva.sh" ]]; then
    MOUNT_EXTRA+=(-v "${SCRIPT_DIR}/serve_qwen4_dva.sh:/opt/qsa_dva/scripts/serve_qwen4_dva.sh:ro")
  fi
  if [[ -f "${PLUGIN_ROOT}/qsa_dva_plugin.py" ]]; then
    MOUNT_EXTRA+=(-v "${PLUGIN_ROOT}/qsa_dva_plugin.py:/opt/qsa_dva/qsa_dva_plugin.py:ro")
  elif [[ -f "${SCRIPT_DIR}/patches/qwen4_qsa_dva/qsa_dva_plugin.py" ]]; then
    MOUNT_EXTRA+=(-v "${SCRIPT_DIR}/patches/qwen4_qsa_dva/qsa_dva_plugin.py:/opt/qsa_dva/qsa_dva_plugin.py:ro")
  fi
fi

OPT_ENVS=()
[[ -n "${MAX_NUM_SEQS:-}" ]] && OPT_ENVS+=(--env QWEN4_MAX_NUM_SEQS="${MAX_NUM_SEQS}")
[[ -n "${MAX_NUM_BATCHED_TOKENS:-}" ]] && OPT_ENVS+=(--env QWEN4_MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS}")
[[ -n "${GPU_MEM_UTIL:-}" ]] && OPT_ENVS+=(--env QWEN4_GPU_MEM_UTIL="${GPU_MEM_UTIL}")
[[ -n "${USE_MTP:-}" ]] && OPT_ENVS+=(--env QWEN4_USE_MTP="${USE_MTP}")
[[ -n "${SPEC_MODE:-}" ]] && OPT_ENVS+=(--env QWEN4_SPEC_MODE="${SPEC_MODE}")
[[ -n "${SPECULATIVE_TOKENS:-}" ]] && OPT_ENVS+=(--env QWEN4_SPECULATIVE_TOKENS="${SPECULATIVE_TOKENS}")
[[ -n "${USE_REPLAYSSM:-}" ]] && OPT_ENVS+=(--env QWEN4_USE_REPLAYSSM="${USE_REPLAYSSM}")
[[ -n "${RECOVERSSM_CUBE_WY:-}" ]] && OPT_ENVS+=(--env ASCEND_RECOVERSSM_CUBE_WY="${RECOVERSSM_CUBE_WY}")
[[ -n "${MAMBA_SSM_DTYPE:-}" ]] && OPT_ENVS+=(--env QWEN4_MAMBA_SSM_DTYPE="${MAMBA_SSM_DTYPE}")
[[ -n "${KV_MODE:-}" ]] && OPT_ENVS+=(--env QWEN4_QSA_KV_MODE="${KV_MODE}")
[[ -n "${GDN_BLOCKS:-}" ]] && OPT_ENVS+=(--env QWEN4_QSA_DVA_GDN_BLOCKS="${GDN_BLOCKS}")
[[ -n "${PLE_BLOCKS:-}" ]] && OPT_ENVS+=(--env QWEN4_QSA_DVA_PLE_BLOCKS="${PLE_BLOCKS}")
[[ -n "${DRAFT_BLOCKS:-}" ]] && OPT_ENVS+=(--env QWEN4_QSA_DVA_DRAFT_BLOCKS="${DRAFT_BLOCKS}")
[[ -n "${SCRATCH_ROWS:-}" ]] && OPT_ENVS+=(--env QWEN4_QSA_DVA_SCRATCH_ROWS="${SCRATCH_ROWS}")
[[ -n "${SCRATCH_MB:-}" ]] && OPT_ENVS+=(--env QWEN4_QSA_DVA_SCRATCH_MB="${SCRATCH_MB}")
[[ -n "${CUDAGRAPH_SIZES:-}" ]] && OPT_ENVS+=(--env QWEN4_CUDAGRAPH_SIZES="${CUDAGRAPH_SIZES}")
[[ -n "${ENABLE_PREFIX_CACHING:-}" ]] && OPT_ENVS+=(--env QWEN4_ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING}")
OPT_ENVS+=(--env QWEN4_MM_MAX_PIXELS="${MM_MAX_PIXELS}" --env QWEN4_MM_MIN_PIXELS="${MM_MIN_PIXELS}")
[[ -n "${MM_ENCODER_CACHE_TOKENS:-}" ]] && OPT_ENVS+=(--env QWEN4_MM_ENCODER_CACHE_TOKENS="${MM_ENCODER_CACHE_TOKENS}")

docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

echo "[start_docker] Launching ${CONTAINER_NAME} (preset=${PRESET}) on NPU [${NPU_DEVICES}] (TP=${TP_SIZE}, port=${PORT}, DVA=${DVA_OFFLOAD}, DVA_GB=${DVA_GB}, HBM_BLOCKS=${HBM_BLOCKS})"
exec docker run \
  --rm \
  --name "${CONTAINER_NAME}" \
  "${SEC_ARGS[@]}" \
  --net=host \
  --shm-size=64g \
  --env ASCEND_RT_VISIBLE_DEVICES="${VISIBLE_DEVS}" \
  --env HCCL_CONNECT_TIMEOUT=7200 \
  --env HCCL_OP_EXPANSION_MODE=AIV \
  --env HCCL_BUFFSIZE=1024 \
  --env PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  --env TASK_QUEUE_ENABLE=1 \
  --env VLLM_USE_MODELSCOPE=false \
  --env MODELSCOPE_HUB_OFFLINE=TRUE \
  --env HF_HUB_OFFLINE=1 \
  --env OMP_NUM_THREADS=1 \
  --env OMP_PROC_BIND=false \
  --env PYTHONUNBUFFERED=1 \
  --env QWEN4_PRESET="${PRESET}" \
  --env QWEN4_MODEL_PATH=/models/target \
  --env QWEN4_PORT="${PORT}" \
  --env QWEN4_SERVED_MODEL_NAME="${SERVED_MODEL_NAME}" \
  --env QWEN4_TP_SIZE="${TP_SIZE}" \
  --env QWEN4_MAX_MODEL_LEN="${MAX_MODEL_LEN}" \
  --env QWEN4_QUANTIZATION="${QUANTIZATION}" \
  --env QWEN4_QSA_DVA_OFFLOAD="${DVA_OFFLOAD}" \
  --env QWEN4_QSA_DVA_GB="${DVA_GB}" \
  --env QWEN4_QSA_DVA_HBM_BLOCKS="${HBM_BLOCKS}" \
  --env QWEN4_QSA_DVA_KV_MEMORY_BYTES="${KV_MEMORY_BYTES}" \
  "${OPT_ENVS[@]}" \
  "${DEV_ARGS[@]}" \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v "${MODEL_DIR}:/models/target:ro" \
  "${MOUNT_EXTRA[@]}" \
  "${IMAGE}" \
  /bin/bash /opt/qsa_dva/scripts/serve_qwen4_dva.sh

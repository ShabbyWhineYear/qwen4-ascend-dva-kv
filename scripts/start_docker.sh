#!/bin/bash
# One-click Docker host launcher for Qwen4-35B-A3B (W4A8 & BF16) with
# Tiered L1 HBM + L2 Host-DRAM DVA Sparse KV Offload on Atlas 800I/T A2 (Ascend 910B1-B4).
#
# Quick start (2x 32GB 910B4 -> 1M native context, 3.7M tiered BF16 KV pool!):
#   MODEL_DIR=/data/models/Qwen4-35B-A3B-w4a8 bash scripts/start_docker.sh
#
# Key environment overrides:
#   IMAGE=docker.cnb.cool/shabbywhineyear/buddhahouse/vllm-ascend:v0.34.0rc1-qwen4moe-dva
#   NPU_DEVICES=0,1              # 2x 32GB (default), or 0 (1x 64GB), or 0,1,2,3 (4x 32GB/64GB)
#   PORT=8000
#   MAX_MODEL_LEN=1048576        # Full native 1M context!
#   MAX_NUM_SEQS=32
#   QUANTIZATION=ascend          # "ascend" for W4A8, "none" for official BF16 weights
#   DVA_OFFLOAD=1                # Set to 0 to disable DVA and run pure HBM
#   DVA_GB=36                    # Host DRAM DVA budget per card (GiB) -> ~3.34M L2 tokens at 36 GiB
#   HBM_BLOCKS=auto              # L1 HBM hot KV blocks ("auto", or 360 for max 415K L1 on 2x32GB, or 0 for pure L2)
#   GDN_BLOCKS=384               # Bounded GDN/PLE HBM blocks
#   AUTO_SETUP_HUGEPAGES=1       # Auto-provision 2MB kernel HugePages when running as root
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PLUGIN_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

IMAGE="${IMAGE:-docker.cnb.cool/shabbywhineyear/buddhahouse/vllm-ascend:v0.34.0rc1-qwen4moe-dva}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4_35b_a3b_dva}"
MODEL_DIR="${MODEL_DIR:-/data/models/Qwen4-35B-A3B-w4a8}"
PORT="${PORT:-8000}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen4-35B-A3B-w4a8}"
NPU_DEVICES="${NPU_DEVICES:-0,1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
USE_MTP="${USE_MTP:-1}"
SPECULATIVE_TOKENS="${SPECULATIVE_TOKENS:-3}"
QUANTIZATION="${QUANTIZATION:-ascend}"

DVA_OFFLOAD="${DVA_OFFLOAD:-1}"
DVA_GB="${DVA_GB:-36}"
HBM_BLOCKS="${HBM_BLOCKS:-auto}"
GDN_BLOCKS="${GDN_BLOCKS:-384}"
SCRATCH_ROWS="${SCRATCH_ROWS:-128}"
KV_MEMORY_BYTES="${KV_MEMORY_BYTES:-auto}"
AUTO_SETUP_HUGEPAGES="${AUTO_SETUP_HUGEPAGES:-1}"

if [[ ! -d "${MODEL_DIR}" ]]; then
  echo "[start_docker] ERROR: MODEL_DIR does not exist: ${MODEL_DIR}" >&2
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
        echo "[start_docker] Tip: Lower DVA_GB (e.g. DVA_GB=24) or free page cache first." >&2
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

MOUNT_PLUGIN=()
# If using stock v0.34.0rc1-qwen4moe without baked-in /opt/qsa_dva, mount local plugin checkout!
if [[ -f "${PLUGIN_ROOT}/qsa_dva_plugin.py" && "${USE_HOST_PLUGIN:-0}" == "1" ]]; then
  MOUNT_PLUGIN=(-v "${PLUGIN_ROOT}:/opt/qsa_dva")
fi

docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

echo "[start_docker] Launching ${CONTAINER_NAME} on NPU [${NPU_DEVICES}] (TP=${TP_SIZE}, port=${PORT}, DVA=${DVA_OFFLOAD}, DVA_GB=${DVA_GB}, HBM_BLOCKS=${HBM_BLOCKS})"
exec docker run \
  --rm \
  --name "${CONTAINER_NAME}" \
  --privileged \
  --net=host \
  --shm-size=64g \
  --env ASCEND_RT_VISIBLE_DEVICES="${NPU_DEVICES}" \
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
  --env QWEN4_MODEL_PATH=/models/target \
  --env QWEN4_PORT="${PORT}" \
  --env QWEN4_SERVED_MODEL_NAME="${SERVED_MODEL_NAME}" \
  --env QWEN4_TP_SIZE="${TP_SIZE}" \
  --env QWEN4_MAX_MODEL_LEN="${MAX_MODEL_LEN}" \
  --env QWEN4_MAX_NUM_SEQS="${MAX_NUM_SEQS}" \
  --env QWEN4_MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS}" \
  --env QWEN4_GPU_MEM_UTIL="${GPU_MEM_UTIL}" \
  --env QWEN4_USE_MTP="${USE_MTP}" \
  --env QWEN4_SPECULATIVE_TOKENS="${SPECULATIVE_TOKENS}" \
  --env QWEN4_QUANTIZATION="${QUANTIZATION}" \
  --env QWEN4_QSA_DVA_OFFLOAD="${DVA_OFFLOAD}" \
  --env QWEN4_QSA_DVA_GB="${DVA_GB}" \
  --env QWEN4_QSA_DVA_HBM_BLOCKS="${HBM_BLOCKS}" \
  --env QWEN4_QSA_DVA_GDN_BLOCKS="${GDN_BLOCKS}" \
  --env QWEN4_QSA_DVA_SCRATCH_ROWS="${SCRATCH_ROWS}" \
  --env QWEN4_QSA_DVA_KV_MEMORY_BYTES="${KV_MEMORY_BYTES}" \
  "${DEV_ARGS[@]}" \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v "${MODEL_DIR}:/models/target:ro" \
  "${MOUNT_PLUGIN[@]}" \
  "${IMAGE}" \
  /bin/bash /opt/qsa_dva/scripts/serve_qwen4_dva.sh

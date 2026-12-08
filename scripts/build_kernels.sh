#!/bin/bash
# Build custom AscendC hybrid L1-HBM + L2-Host-DVA kernels (qsa_dva_ops)
# and the SoC-agnostic MemFabric pure-C shim (libmf_hybm_accoffload_shim.so).
#
# Usage:
#   bash scripts/build_kernels.sh                 # Auto-detect current NPU SoC
#   bash scripts/build_kernels.sh ascend910b4     # Build for a specific SoC
#   bash scripts/build_kernels.sh all-910b        # Pre-build all 6 Atlas 800I/T A2 910B SoCs
#   bash scripts/build_kernels.sh ascend910b2 /tmp/out_dir
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CSRC_DIR="${ROOT_DIR}/csrc"

TARGET_ARG="${1:-auto}"
OUT_DIR_OVERRIDE="${2:-}"

# Locate CANN toolkit
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
  for cand in /usr/local/Ascend/cann-* /usr/local/Ascend/cann /usr/local/Ascend/ascend-toolkit/latest; do
    if [[ -d "${cand}" && -f "${cand}/set_env.sh" ]]; then
      ASCEND_HOME_PATH="${cand}"
      break
    fi
  done
fi
if [[ -z "${ASCEND_HOME_PATH:-}" || ! -d "${ASCEND_HOME_PATH}" ]]; then
  echo "[build_kernels] ERROR: Cannot find CANN installation under /usr/local/Ascend" >&2
  exit 1
fi

set +u
source "${ASCEND_HOME_PATH}/set_env.sh" 2>/dev/null || true
set -u

ARCH="$(uname -m)"
if [[ "${ARCH}" == "aarch64" || "${ARCH}" == "arm64" ]]; then
  CANN_ARCH="aarch64-linux"
else
  CANN_ARCH="x86_64-linux"
fi

CANN_ARCH_DIR="${ASCEND_HOME_PATH}/${CANN_ARCH}"
ASCENDC_CMAKE="${CANN_ARCH_DIR}/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
if [[ ! -f "${ASCENDC_CMAKE}" ]]; then
  ASCENDC_CMAKE="${ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
fi
if [[ ! -f "${ASCENDC_CMAKE}" ]]; then
  echo "[build_kernels] ERROR: ascendc.cmake not found under ${ASCEND_HOME_PATH}" >&2
  exit 1
fi

# Always build pure-C SoC-agnostic MemFabric shim (zero device fatbin, ~8 KB)
mkdir -p "${ROOT_DIR}/prebuilt"
gcc -O2 -shared -fPIC "${CSRC_DIR}/mf_accoffload_shim.c" -o "${ROOT_DIR}/prebuilt/libmf_hybm_accoffload_shim.so"
echo "[build_kernels] Built ${ROOT_DIR}/prebuilt/libmf_hybm_accoffload_shim.so"

PY_INC="$(TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')"
EXT_SUFFIX="$(TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX") or ".so")')"
TORCH_DIR="$(TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c 'import os, torch; print(os.path.dirname(torch.__file__))')"
TNPU_DIR="$(TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c 'import os, importlib.util; s=importlib.util.find_spec("torch_npu"); print(os.path.dirname(s.origin))')"

detect_soc() {
  local detected=""
  if command -v npu-smi >/dev/null 2>&1; then
    detected="$(npu-smi info 2>/dev/null | grep -oE '910B[0-9A-Za-z_-]*|910_93[0-9]*' | head -n 1 || true)"
  fi
  if [[ -n "${detected}" ]]; then
    echo "ascend${detected}" | tr '[:upper:]' '[:lower:]'
  else
    echo "ascend910b4"
  fi
}

build_one_soc() {
  local soc="$1"
  local out_dir="$2"
  local bdir="/tmp/qsa_dva_build_${soc}_$$"
  echo "[build_kernels] Compiling qsa_dva_ops for SOC_VERSION=${soc} (${CANN_ARCH}) -> ${out_dir}"
  rm -rf "${bdir}" && mkdir -p "${bdir}" "${out_dir}"

  cmake -S "${CSRC_DIR}" -B "${bdir}" \
    -DSOC_VERSION="${soc}" \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}" \
    -DCONFIG_ASCENDC_CMAKE="${ASCENDC_CMAKE}"
  cmake --build "${bdir}" -j"$(nproc 2>/dev/null || echo 8)"

  local out_so="${out_dir}/qsa_dva_ops${EXT_SUFFIX}"
  g++ -O3 -std=c++17 -fPIC -shared \
    -DTORCH_EXTENSION_NAME=qsa_dva_ops \
    -D_GLIBCXX_USE_CXX11_ABI=1 \
    -I"${CSRC_DIR}" \
    -I"${PY_INC}" \
    -I"${TORCH_DIR}/include" \
    -I"${TORCH_DIR}/include/torch/csrc/api/include" \
    -I"${TNPU_DIR}/include" \
    -I"${CANN_ARCH_DIR}/include" \
    "${CSRC_DIR}/qsa_dva_launch.cpp" \
    "${bdir}/lib/libqsa_dva_kernel.a" \
    -L"${TORCH_DIR}/lib" -ltorch -ltorch_cpu -ltorch_python -lc10 \
    -L"${TNPU_DIR}/lib" -ltorch_npu \
    -L"${CANN_ARCH_DIR}/lib64" -lruntime -lascendcl \
    -Wl,-rpath,"${TORCH_DIR}/lib" -Wl,-rpath,"${TNPU_DIR}/lib" -Wl,-rpath,"${CANN_ARCH_DIR}/lib64" \
    -o "${out_so}"

  rm -rf "${bdir}"
  ls -lh "${out_so}"
}

if [[ "${TARGET_ARG}" == "all-910b" ]]; then
  for soc in ascend910b1 ascend910b2 ascend910b2c ascend910b3 ascend910b4 ascend910b4-1; do
    build_one_soc "${soc}" "${ROOT_DIR}/prebuilt/${soc}"
  done
  echo "[build_kernels] Successfully pre-compiled all 6 Atlas 800I/T A2 (Ascend 910B) SoCs!"
else
  SOC="${TARGET_ARG}"
  if [[ "${SOC}" == "auto" ]]; then
    SOC="$(detect_soc)"
  fi
  SOC="$(echo "${SOC}" | tr '[:upper:]' '[:lower:]')"
  OUT_DIR="${OUT_DIR_OVERRIDE:-${ROOT_DIR}/prebuilt/${SOC}}"
  build_one_soc "${SOC}" "${OUT_DIR}"
fi

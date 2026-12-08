# Thin incremental Docker layer (~5 MB) adding Qwen4 QSA Tiered L1-HBM + L2-Host-DVA
# Sparse KV Offload (inspired by MiniMax-AI/MFlashKV) with pre-compiled AscendC AIV kernels
# for all Atlas 800I/T A2 (Ascend 910B1 / 910B2 / 910B2C / 910B3 / 910B4 / 910B4-1) chips.
#
# Pre-built public mirror (China domestic high-speed pull):
#   docker pull docker.cnb.cool/shabbywhineyear/buddhahouse/vllm-ascend:v0.34.0rc1-qwen4moe-dva
#
# Build locally from this repo root:
#   docker build -f docker/Dockerfile -t vllm-ascend:v0.34.0rc1-qwen4moe-dva .
ARG BASE_IMAGE=docker.cnb.cool/shabbywhineyear/buddhahouse/vllm-ascend:v0.34.0rc1-qwen4moe
FROM ${BASE_IMAGE}

COPY csrc/ /opt/qsa_dva/csrc/
COPY scripts/ /opt/qsa_dva/scripts/
COPY qsa_dva_plugin.py /opt/qsa_dva/qsa_dva_plugin.py

RUN set -eu \
    && chmod +x /opt/qsa_dva/scripts/*.sh /opt/qsa_dva/scripts/*.py \
    && bash /opt/qsa_dva/scripts/build_kernels.sh all-910b \
    && TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 /opt/qsa_dva/scripts/install_hooks.py \
    && TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -m py_compile /opt/qsa_dva/qsa_dva_plugin.py

COPY tests/ /opt/qsa_dva/tests/
RUN chmod +x /opt/qsa_dva/tests/*.py

ENV PYTHONPATH="/opt/qsa_dva:${PYTHONPATH}"

# Thin incremental Docker layer (~10 MB) adding Qwen4 QSA v3 Tiered Hybrid-Compressed
# L1-HBM + L2-Host-DVA Sparse KV Engine + DFlash2 / GDN RecoverSSM + Pure-Cube WY-Gram
# Verify + Dual-Track Align + Chunked 1024-tok ACLGraph GBSA + Triton Gate / CoW patches
# with pre-compiled pure-vector SIMD AscendC AIV kernels (7 kv_modes: 0..6) for all
# Atlas 800I/T A2 (Ascend 910B1 / 910B2 / 910B2C / 910B3 / 910B4 / 910B4-1) chips.
#
# Pre-built public mirror (China domestic high-speed pull):
#   docker pull docker.cnb.cool/shabbywhineyear/buddhahouse/vllm-ascend:v0.34.0rc1-qwen4moe-dva-v3
#
# Build locally from this repo root:
#   docker build -f docker/Dockerfile -t vllm-ascend:v0.34.0rc1-qwen4moe-dva-v3 .
ARG BASE_IMAGE=docker.cnb.cool/shabbywhineyear/buddhahouse/vllm-ascend:v0.34.0rc1-qwen4moe
FROM ${BASE_IMAGE}

COPY csrc/ /opt/qsa_dva/csrc/
COPY scripts/ /opt/qsa_dva/scripts/
COPY qsa_dva_plugin.py /opt/qsa_dva/qsa_dva_plugin.py

RUN set -eu \
    && chmod +x /opt/qsa_dva/scripts/*.sh /opt/qsa_dva/scripts/*.py \
    && bash /opt/qsa_dva/scripts/build_kernels.sh all-910b \
    && TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 /opt/qsa_dva/scripts/install_hooks.py \
    && TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -m py_compile \
        /opt/qsa_dva/qsa_dva_plugin.py \
        /vllm-workspace/vllm/vllm/model_executor/models/config.py \
        /vllm-workspace/vllm/vllm/models/qwen4_exp/amd/model.py \
        /vllm-workspace/vllm/vllm/models/qwen4_exp/amd/qsa.py \
        /vllm-workspace/vllm/vllm/v1/attention/backends/mamba_attn.py \
        /vllm-workspace/vllm-ascend/vllm_ascend/models/qwen_gdn_recoverssm.py \
        /vllm-workspace/vllm-ascend/vllm_ascend/models/qwen4_exp/model.py \
        /vllm-workspace/vllm-ascend/vllm_ascend/models/qwen4_exp/cache_config.py \
        /vllm-workspace/vllm-ascend/vllm_ascend/models/qwen4_exp/qsa.py \
        /vllm-workspace/vllm-ascend/vllm_ascend/ops/triton/qwen4_exp/gate.py \
        /vllm-workspace/vllm-ascend/vllm_ascend/ops/triton/gdn/gdn_recoverssm_verify.py \
        /vllm-workspace/vllm-ascend/vllm_ascend/worker/v2/model_states/mamba_hybrid.py \
        /vllm-workspace/vllm-ascend/vllm_ascend/models/qwen3_dflash2.py \
        /vllm-workspace/vllm-ascend/vllm_ascend/platform.py

COPY tests/ /opt/qsa_dva/tests/
RUN chmod +x /opt/qsa_dva/tests/*.py

ENV PYTHONPATH="/opt/qsa_dva:${PYTHONPATH}"

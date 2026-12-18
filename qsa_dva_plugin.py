"""Qwen4 QSA Tiered L1-HBM + L2-Host-DRAM DVA Sparse KV Offload v2 plugin for vLLM-Ascend.

Inspired by MiniMax-AI/MFlashKV (https://github.com/MiniMax-AI/MFlashKV), adapted for
Huawei Atlas 800I/T A2 (Ascend 910B1 / 910B2 / 910B2C / 910B3 / 910B4 / 910B4-1) and A3.

Activated strictly when env var QWEN4_QSA_DVA_OFFLOAD=1 (complete no-op when 0/unset).
v2 upgrades v1 with:
  1. Custom pure-vector SIMD AscendC kernels (qsa_dva_ops, auto-loaded per SoC):
     - Adaptive 2D AIV team scheduling + block-contiguous row ownership (87.5% BT hit on DFlash2)
     - True 3-stage double-buffered pipelining (MTE2 || VEC || MTE3)
     - 7 runtime-selectable KV compression / hybrid-tier modes (QWEN4_QSA_KV_MODE):
         0 = BF16     (L1=BF16,     L2=BF16       1.00x, bit-exact — default)
         1 = INT8_G32 (L1=INT8_G32, L2=INT8_G32   1.78x, ~40 dB SNR)
         2 = K8V4_TQ  (L1=K8V4_TQ,  L2=K8V4_TQ    2.29x, WHT-32 + G32 U4 V)
         3 = K4V4_TQ  (L1=K4V4_TQ,  L2=K4V4_TQ    3.20x, WHT-32 + G32 U4 K+V)
         4 = HYB_INT8 (L1=Zero-Copy BF16, L2=INT8_G32 1.78x)
         5 = HYB_K8V4 (L1=Zero-Copy BF16, L2=K8V4_TQ  2.29x)
         6 = HYB_K4V4 (L1=Zero-Copy BF16, L2=K4V4_TQ  3.20x — Champion v3!)
  2. Multi-pool decoupled KV coordinator: independent QSA, GDN, PLE, and per-layer unpadded
     DFlash2 SlidingWindow pools with pool-aware CoW block copy (including L1<->L2 transcode).
  3. Zero-leak iterative union-GBSA work stack supporting batch=8192 up to full 1M context.
"""

from __future__ import annotations

import fcntl
import glob
import importlib.util
import math
import os
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from typing import Any

import torch
import torch_npu
from vllm.logger import logger
from vllm.utils.math_utils import round_up

_PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
if _PLUGIN_DIR not in sys.path:
    sys.path.insert(0, _PLUGIN_DIR)

_INSTALLED_PLATFORM = False
_INSTALLED_WORKER = False

# Strong references to prevent GC of MemFabric Host DRAM slabs.
_HOST_SLAB_REFS: list[Any] = []
_OFFLOAD_INITIALIZED = False

# Per-256-elem chunk byte sizes by kv_mode (must match qsa_dva_kernels_v2.cpp!)
# Tuple: (mode_name, l1_k_chunk_b, l1_v_chunk_b, l2_k_chunk_b, l2_v_chunk_b)
_MODE_SPECS: dict[int, tuple[str, int, int, int, int]] = {
    0: ("BF16",     512, 512, 512, 512),
    1: ("INT8_G32", 288, 288, 288, 288),
    2: ("K8V4_TQ",  288, 160, 288, 160),
    3: ("K4V4_TQ",  160, 160, 160, 160),
    4: ("HYB_INT8", 512, 512, 288, 288),
    5: ("HYB_K8V4", 512, 512, 288, 160),
    6: ("HYB_K4V4", 512, 512, 160, 160),
}


@dataclass(frozen=True)
class DvaLayerInfo:
    dva_base: int
    max_phys_pages: int
    num_kv_heads: int
    head_dim: int
    kv_mode: int = 0
    hbm_k: torch.Tensor | None = None
    hbm_v: torch.Tensor | None = None
    hbm_k_addr: int = 0
    hbm_v_addr: int = 0
    hbm_phys_pages: int = 0
    l1_blocks: int = 0
    block_size: int = 0
    l1_k_tok_bytes: int = 0
    l1_v_tok_bytes: int = 0
    k_tok_bytes: int = 0
    v_tok_bytes: int = 0
    host_slab: torch.Tensor | None = None


# Keyed by kv_cache[0].data_ptr() -> DvaLayerInfo
QSA_DVA_REGISTRY: dict[int, DvaLayerInfo] = {}
_QSA_MAIN_V_PTRS: set[int] = set()

# Per-layer allocation metadata handed from _allocate_kv_cache -> _reshape_kv_cache_v2
_DVA_ALLOC_META: dict[str, dict[str, Any]] = {}

# Pool routing metadata for pool-aware copy-on-write block copies
_GROUP_POOL_KIND: dict[int, str] = {}
_TENSOR_POOL_META: dict[int, tuple[str, int]] = {}
_POOL_NUM_BLOCKS: dict[str, int] = {}


def is_enabled() -> bool:
    return os.environ.get("QWEN4_QSA_DVA_OFFLOAD", "0") == "1"


def kv_mode() -> int:
    m = int(os.environ.get("QWEN4_QSA_KV_MODE", "0"))
    if m not in _MODE_SPECS:
        raise ValueError(f"Unsupported QWEN4_QSA_KV_MODE={m}; expected one of {tuple(_MODE_SPECS)}")
    return m


def l1_is_bf16(mode: int | None = None) -> bool:
    m = kv_mode() if mode is None else mode
    return m == 0 or m >= 4


def kv_mode_chunk_bytes(mode: int | None = None) -> tuple[str, int, int]:
    """Return (mode_name, l2_k_chunk_b, l2_v_chunk_b)."""
    m = kv_mode() if mode is None else mode
    name, _, _, l2_k, l2_v = _MODE_SPECS[m]
    return name, l2_k, l2_v


def qsa_main_tier_token_bytes(spec: Any, mode: int | None = None) -> tuple[int, int, int, int]:
    """Return (l1_k_tb, l1_v_tb, l2_k_tb, l2_v_tb) for one QSA_MAIN token under kv_mode."""
    m = kv_mode() if mode is None else mode
    _, l1_k, l1_v, l2_k, l2_v = _MODE_SPECS[m]
    token_elems = int(spec.num_kv_heads) * int(spec.head_size)
    if token_elems % 256 != 0:
        raise ValueError(f"QSA_MAIN token_elems={token_elems} must be a multiple of 256")
    n_chunks = token_elems // 256
    return n_chunks * l1_k, n_chunks * l1_v, n_chunks * l2_k, n_chunks * l2_v


def qsa_main_token_bytes(spec: Any, mode: int | None = None) -> tuple[int, int]:
    """Return (l2_k_tok_bytes, l2_v_tok_bytes) for one QSA_MAIN token under kv_mode."""
    _, _, l2_k, l2_v = qsa_main_tier_token_bytes(spec, mode)
    return l2_k, l2_v


def dva_pool_gb() -> float:
    return float(os.environ.get("QWEN4_QSA_DVA_GB", "36"))


def gdn_hbm_blocks() -> int:
    return int(os.environ.get("QWEN4_QSA_DVA_GDN_BLOCKS", "384"))


def ple_hbm_blocks() -> int:
    return int(os.environ.get("QWEN4_QSA_DVA_PLE_BLOCKS", "1024"))


def draft_hbm_blocks() -> int:
    return int(os.environ.get("QWEN4_QSA_DVA_DRAFT_BLOCKS", "1536"))


def hbm_l1_blocks() -> int:
    raw = os.environ.get("QWEN4_QSA_DVA_HBM_BLOCKS", "0").strip().lower()
    if not raw or raw == "auto":
        return 0
    return max(0, int(raw))


def max_scratch_rows() -> int:
    return int(os.environ.get("QWEN4_QSA_DVA_SCRATCH_ROWS", "256"))


def mm_encoder_cache_tokens() -> int:
    raw = os.environ.get("QWEN4_MM_ENCODER_CACHE_TOKENS", "0").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


_QSA_DVA_OPS_MOD: Any = None


def _detect_npu_soc() -> str:
    env_soc = os.environ.get("QWEN4_QSA_DVA_SOC", "").strip().lower()
    if env_soc:
        return env_soc
    try:
        dev_name = str(torch_npu.npu.get_device_name(0)).strip()
        if dev_name:
            norm = dev_name.lower().replace(" ", "")
            if not norm.startswith("ascend"):
                norm = "ascend" + norm
            return norm
    except Exception:
        pass
    try:
        out = subprocess.check_output(["npu-smi", "info"], text=True, stderr=subprocess.DEVNULL, timeout=5)
        m = re.search(r"(910B[0-9A-Za-z_-]*|910_93[0-9]*)", out, re.IGNORECASE)
        if m:
            return "ascend" + m.group(1).lower()
    except Exception:
        pass
    return "ascend910b4"


def _load_so_module(so_path: str) -> Any:
    spec = importlib.util.spec_from_file_location("qsa_dva_ops", so_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create import spec for {so_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["qsa_dva_ops"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_qsa_dva_ops() -> Any:
    """Load the SoC-matched qsa_dva_ops AscendC extension (prebuilt or auto-compiled)."""
    global _QSA_DVA_OPS_MOD
    if _QSA_DVA_OPS_MOD is not None:
        return _QSA_DVA_OPS_MOD
    if "qsa_dva_ops" in sys.modules:
        _QSA_DVA_OPS_MOD = sys.modules["qsa_dva_ops"]
        return _QSA_DVA_OPS_MOD

    soc = _detect_npu_soc()
    cache_dir = os.path.join("/tmp/qsa_dva_cache", soc)
    search_dirs = [
        os.path.join(_PLUGIN_DIR, "prebuilt", soc),
        cache_dir,
        _PLUGIN_DIR,
    ]
    for d in search_dirs:
        matches = sorted(glob.glob(os.path.join(d, "qsa_dva_ops*.so")))
        if matches:
            logger.info_once("Loading QSA DVA v2 AscendC kernel (%s): %s", soc, matches[0])
            _QSA_DVA_OPS_MOD = _load_so_module(matches[0])
            return _QSA_DVA_OPS_MOD

    build_script = os.path.join(_PLUGIN_DIR, "scripts", "build_kernels.sh")
    if not os.path.isfile(build_script):
        raise RuntimeError(
            f"No prebuilt qsa_dva_ops*.so found for SoC '{soc}' in {search_dirs} "
            f"and build script missing: {build_script}"
        )
    os.makedirs(cache_dir, exist_ok=True)
    lock_path = os.path.join(cache_dir, ".build.lock")
    with open(lock_path, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        matches = sorted(glob.glob(os.path.join(cache_dir, "qsa_dva_ops*.so")))
        if not matches:
            logger.info("Auto-compiling qsa_dva_ops AscendC kernels for SoC=%s into %s ...", soc, cache_dir)
            subprocess.check_call(["bash", build_script, soc, cache_dir])
            matches = sorted(glob.glob(os.path.join(cache_dir, "qsa_dva_ops*.so")))
    if not matches:
        raise RuntimeError(f"Auto-compilation succeeded but no qsa_dva_ops*.so found in {cache_dir}")
    _QSA_DVA_OPS_MOD = _load_so_module(matches[0])
    return _QSA_DVA_OPS_MOD


def scratch_pages_per_row() -> int:
    return 17  # 17 * 128 = 2176 tokens >= 2048 + 3 residual


def _compact_gdn_layout(layout) -> tuple[int, int, int, int]:
    """Return (r1_off, r2_off, r3_off, gdn_page_bytes) without r0 dead padding."""
    r1 = layout.region("r1")
    r2 = layout.region("r2")
    r3 = next((reg for reg in layout.regions if reg.name == "r3"), None)
    align = max(512, int(getattr(layout, "alignment", 512)))
    r1_off = 0
    r2_off = round_up(int(r1.page_size_bytes), align)
    if r3 is not None:
        r3_off = round_up(r2_off + int(r2.page_size_bytes), align)
        gdn_page_bytes = round_up(r3_off + int(r3.page_size_bytes), align)
    else:
        r3_off = -1
        gdn_page_bytes = round_up(r2_off + int(r2.page_size_bytes), align)
    return r1_off, r2_off, r3_off, gdn_page_bytes


def _draft_swa_page_bytes(owner: Any) -> int:
    """Use unpadded SlidingWindowSpec page_size_bytes on its dedicated draft pool."""
    return int(getattr(owner.spec, "unpadded_page_size_bytes", owner.spec.page_size_bytes))


def _is_draft_swa_spec(spec: Any) -> bool:
    from vllm.v1.kv_cache_interface import AttentionSpec, SlidingWindowSpec
    from vllm_ascend.models.qwen4_exp import cache_config as cc

    if isinstance(spec, SlidingWindowSpec):
        return True
    # Native DFlash2 sliding window may wrap AttentionSpec with is_draft=True
    if isinstance(spec, AttentionSpec) and getattr(spec, "is_draft", False) and not isinstance(spec, cc.HiddenStateCacheSpec):
        return True
    return False


class QSADvaScratchPool:
    """Shared fixed-address NPU BF16 scratch buffer reused across all QSA layers."""

    def __init__(
        self,
        device: torch.device,
        num_kv_heads: int,
        head_dim: int,
        groups_cap: int,
        max_rows: int,
        sppr: int,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.device = device
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.groups_cap = groups_cap
        self.max_rows = max_rows
        self.sppr = sppr
        self.page_size = 128
        self.total_pages = max_rows * sppr
        self.total_4tok_groups = self.total_pages * 32

        self.k = torch.empty(
            (self.total_pages, self.page_size, num_kv_heads, head_dim),
            dtype=dtype,
            device=device,
        )
        self.v = torch.empty(
            (self.total_pages, self.page_size, num_kv_heads, head_dim),
            dtype=dtype,
            device=device,
        )
        self.sparse_idx = torch.empty((1, max_rows, groups_cap), dtype=torch.int32, device=device)
        self.sparse_count = torch.empty((1, max_rows), dtype=torch.int32, device=device)
        self.visible_lens = torch.empty((max_rows,), dtype=torch.int32, device=device)
        self.cu_q = torch.arange(max_rows + 1, dtype=torch.int64, device=device)
        self.bt = torch.arange(self.total_pages, dtype=torch.int32, device=device).view(max_rows, sppr).contiguous()
        self.id_bt_1d = torch.arange(self.total_pages, dtype=torch.int32, device=device).unsqueeze(0).contiguous()
        logger.info_once(
            "Allocated shared QSA DVA v2 NPU scratch pool: %d rows x %d pages (%.1f MiB total)",
            max_rows,
            sppr,
            (self.k.nbytes + self.v.nbytes) / (1024 * 1024),
        )


_SCRATCH_POOLS: dict[tuple[Any, ...], QSADvaScratchPool] = {}


def get_scratch_pool(
    device: torch.device,
    num_kv_heads: int,
    head_dim: int,
    groups_cap: int,
    dtype: torch.dtype = torch.bfloat16,
) -> QSADvaScratchPool:
    key = (device, num_kv_heads, head_dim, groups_cap, dtype)
    pool = _SCRATCH_POOLS.get(key)
    if pool is None:
        pool = QSADvaScratchPool(
            device=device,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            groups_cap=groups_cap,
            max_rows=max_scratch_rows(),
            sppr=scratch_pages_per_row(),
            dtype=dtype,
        )
        _SCRATCH_POOLS[key] = pool
    return pool


def _install_cache_config_patch() -> None:
    import threading
    import vllm.v1.core.kv_cache_planning as planning_mod
    import vllm_ascend.core.kv_cache_config_builder as builder_mod
    import vllm_ascend.models.qwen4_exp.cache_config as cc

    orig_pool_bytes = cc.get_qwen4_exp_pool_bytes_per_block
    orig_kv_config = cc.get_qwen4_exp_kv_cache_config
    orig_get_kv_cache_configs = planning_mod.get_kv_cache_configs

    _plan_tls = threading.local()

    def _qsa_tier_block_bytes(layout1) -> tuple[int, int, int, int, int]:
        """Return (qsa_block_size, l1_k_blk_b, l1_v_blk_b, l2_k_blk_b, l2_v_blk_b) for one QSA_MAIN layer."""
        mode = kv_mode()
        for o in layout1.owners:
            if o.role == cc.QSA_MAIN:
                bs = int(getattr(o.spec, "block_size", 1152))
                l1_k_tb, l1_v_tb, l2_k_tb, l2_v_tb = qsa_main_tier_token_bytes(o.spec, mode)
                return bs, bs * l1_k_tb, bs * l1_v_tb, bs * l2_k_tb, bs * l2_v_tb
        r0_p = layout1.region("r0").page_size_bytes
        return 1152, r0_p // 2, r0_p // 2, r0_p // 2, r0_p // 2

    def patched_pool_bytes(kv_cache_groups):
        if not is_enabled():
            return orig_pool_bytes(kv_cache_groups)
        layout1 = cc.build_qwen4_kv_cache_layout(kv_cache_groups, num_blocks=1)
        if layout1 is None:
            return None
        r4_p = layout1.region("r4").page_size_bytes
        r5_p = layout1.region("r5").page_size_bytes
        # Draft SWA layers use a bounded pool (draft_hbm_blocks), NOT linear num_blocks!
        non_draft_hidden_p = sum(
            cc._private_page_bytes(o)
            for o in layout1.owners
            if o.role == cc.HIDDEN and not _is_draft_swa_spec(o.spec)
        )
        return layout1.slot_count * (r4_p + r5_p) + non_draft_hidden_p

    def _build_tiered_kv_cache_config(
        vllm_config,
        kv_cache_groups,
        layout1,
        num_blocks: int,
        *,
        log_summary: bool,
    ):
        r0_p = layout1.region("r0").page_size_bytes
        r4_p = layout1.region("r4").page_size_bytes
        r5_p = layout1.region("r5").page_size_bytes
        num_qsa_layers = sum(1 for o in layout1.owners if o.role == cc.QSA_MAIN)
        gdn_group_counts = Counter(o.group_id for o in layout1.owners if o.role == cc.GDN)
        gdn_slot_count = max(gdn_group_counts.values(), default=0)
        gdn_blocks = gdn_hbm_blocks()
        draft_blocks = draft_hbm_blocks()
        private_owners = [o for o in layout1.owners if o.role in (cc.HIDDEN, cc.PLE)]
        draft_swa_owners = [o for o in private_owners if o.role == cc.HIDDEN and _is_draft_swa_spec(o.spec)]
        default_scratch_mb = max(384, int(math.ceil(max_scratch_rows() * 2.25)) + 64)
        scratch_reserve = int(os.environ.get("QWEN4_QSA_DVA_SCRATCH_MB", str(default_scratch_mb))) * 1024 * 1024

        mode = kv_mode()
        mode_name, _, _ = kv_mode_chunk_bytes(mode)
        qsa_block_size, l1_k_blk_b, l1_v_blk_b, l2_k_blk_b, l2_v_blk_b = _qsa_tier_block_bytes(layout1)
        l1_kv_blk_b = l1_k_blk_b + l1_v_blk_b
        l2_kv_blk_b = l2_k_blk_b + l2_v_blk_b
        l1_per_block = max(1, num_qsa_layers * l1_kv_blk_b)
        dva_per_block = max(1, num_qsa_layers * l2_kv_blk_b)
        req_l1_blocks = hbm_l1_blocks()
        ple_blocks = ple_hbm_blocks()

        eff_gdn_blocks = min(gdn_blocks, num_blocks)
        eff_ple_blocks = min(ple_blocks, num_blocks)
        eff_draft_blocks = min(draft_blocks, num_blocks)
        eff_l1_blocks = min(req_l1_blocks, num_blocks)
        eff_dva_blocks = max(0, num_blocks - eff_l1_blocks)

        if log_summary:
            _, _, _, gdn_page_b = _compact_gdn_layout(layout1)
            dva_gib = (eff_dva_blocks * dva_per_block) / (1024 ** 3)
            l1_gib = (eff_l1_blocks * l1_per_block) / (1024 ** 3)
            r45_gib = (num_blocks * layout1.slot_count * (r4_p + r5_p)) / (1024 ** 3)
            gdn_gib = (eff_gdn_blocks * gdn_slot_count * gdn_page_b) / (1024 ** 3)
            draft_gib = (
                eff_draft_blocks * sum(_draft_swa_page_bytes(o) for o in draft_swa_owners)
            ) / (1024 ** 3)
            comp_ratio = r0_p / max(1, l2_kv_blk_b)
            logger.info_once(
                "Qwen4 QSA Tiered v2 [%s L2=%.2fx]: %d blocks (~%.2fM tokens, blk=%d) = L1 HBM[%d] (%.2f GiB, ~%.0fK tok) + "
                "L2 Host DVA[%d] (%.2f GiB), HBM=%.2f GiB/card (L1=%.2f + r4+r5=%.2f + GDN[%d]=%.2f + DraftSWA[%d]=%.2f + scratch=%d MiB)",
                mode_name,
                comp_ratio,
                num_blocks,
                (num_blocks * qsa_block_size) / 1e6,
                qsa_block_size,
                eff_l1_blocks,
                l1_gib,
                (eff_l1_blocks * qsa_block_size) / 1e3,
                eff_dva_blocks,
                dva_gib,
                l1_gib + r45_gib + gdn_gib + draft_gib,
                l1_gib,
                r45_gib,
                eff_gdn_blocks,
                gdn_gib,
                eff_draft_blocks if draft_swa_owners else 0,
                draft_gib,
                scratch_reserve // (1024 * 1024),
            )

        layout = cc.build_qwen4_kv_cache_layout(kv_cache_groups, num_blocks=num_blocks)
        assert layout is not None
        backing_size = layout.slot_count * layout.slot_backing_size
        region_by_role = {
            cc.QSA_MAIN: "r0",
            cc.QSA_RAW: "r4",
            cc.QSA_COMPRESSED: "r5",
            cc.GDN: "r1",
        }
        tensors = []
        for role, region_name in region_by_role.items():
            owners_by_group: dict[int, list[Any]] = {}
            for owner in layout.owners:
                if owner.role == role:
                    owners_by_group.setdefault(owner.group_id, []).append(owner)
            region = layout.region(region_name)
            for group_owners in owners_by_group.values():
                owners = sorted(group_owners, key=lambda o: o.slot)
                tensors.append(
                    cc.KVCacheTensor(
                        size=backing_size,
                        layers=[o.layer_name for o in owners],
                        layer_stride=layout.slot_backing_size,
                        block_stride=region.block_stride,
                        offset=region.offset + owners[0].slot * layout.slot_backing_size,
                    )
                )
        for o in private_owners:
            if o.role == cc.PLE:
                pb = cc._private_page_bytes(o)
                n_priv = eff_ple_blocks
            elif _is_draft_swa_spec(o.spec):
                pb = _draft_swa_page_bytes(o)
                n_priv = eff_draft_blocks
            else:
                pb = cc._private_page_bytes(o)
                n_priv = num_blocks
            tensors.append(
                cc.KVCacheTensor(
                    size=pb * n_priv,
                    layers=[o.layer_name],
                    layer_stride=pb * n_priv,
                    block_stride=pb,
                    offset=0,
                )
            )
        return cc.KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=tensors,
            kv_cache_groups=kv_cache_groups,
            prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
        )

    def patched_kv_config(vllm_config, kv_cache_groups, available_memory):
        if not is_enabled():
            return orig_kv_config(vllm_config, kv_cache_groups, available_memory)
        layout1 = cc.build_qwen4_kv_cache_layout(kv_cache_groups, num_blocks=1)
        if layout1 is None:
            return None

        r0_p = layout1.region("r0").page_size_bytes
        r4_p = layout1.region("r4").page_size_bytes
        r5_p = layout1.region("r5").page_size_bytes
        private_owners = [o for o in layout1.owners if o.role in (cc.HIDDEN, cc.PLE)]
        non_draft_hidden_per_block = sum(
            cc._private_page_bytes(o)
            for o in private_owners
            if o.role == cc.HIDDEN and not _is_draft_swa_spec(o.spec)
        )
        draft_swa_per_block = sum(
            _draft_swa_page_bytes(o)
            for o in private_owners
            if o.role == cc.HIDDEN and _is_draft_swa_spec(o.spec)
        )
        hbm_per_block = max(1, layout1.slot_count * (r4_p + r5_p) + non_draft_hidden_per_block)
        inferred_blocks = max(1, available_memory // hbm_per_block)

        if inferred_blocks == 1 and available_memory <= hbm_per_block:
            return _build_tiered_kv_cache_config(
                vllm_config, kv_cache_groups, layout1, 1, log_summary=False
            )

        ctx = getattr(_plan_tls, "ctx", None)
        if (
            ctx is not None
            and inferred_blocks in ctx["planned_counts"]
            and inferred_blocks not in ctx["budget_counts"]
        ):
            return _build_tiered_kv_cache_config(
                vllm_config, kv_cache_groups, layout1, inferred_blocks, log_summary=False
            )

        num_qsa_layers = sum(1 for o in layout1.owners if o.role == cc.QSA_MAIN)
        gdn_group_counts = Counter(o.group_id for o in layout1.owners if o.role == cc.GDN)
        gdn_slot_count = max(gdn_group_counts.values(), default=0)
        gdn_blocks = gdn_hbm_blocks()
        ple_blocks = ple_hbm_blocks()
        draft_blocks = draft_hbm_blocks()
        ple_per_block = sum(cc._private_page_bytes(o) for o in private_owners if o.role == cc.PLE)

        default_scratch_mb = max(384, int(math.ceil(max_scratch_rows() * 2.25)) + 64)
        scratch_reserve = int(os.environ.get("QWEN4_QSA_DVA_SCRATCH_MB", str(default_scratch_mb))) * 1024 * 1024

        _, l1_k_blk_b, l1_v_blk_b, l2_k_blk_b, l2_v_blk_b = _qsa_tier_block_bytes(layout1)
        l1_per_block = max(1, num_qsa_layers * (l1_k_blk_b + l1_v_blk_b))
        dva_per_block = max(1, num_qsa_layers * (l2_k_blk_b + l2_v_blk_b))
        req_l1_blocks = hbm_l1_blocks()
        l1_hbm_bytes = req_l1_blocks * l1_per_block

        _, _, _, gdn_page_b = _compact_gdn_layout(layout1)
        fixed_hbm = (
            gdn_slot_count * gdn_blocks * gdn_page_b
            + ple_per_block * ple_blocks
            + draft_swa_per_block * draft_blocks
            + scratch_reserve
            + l1_hbm_bytes
        )
        avail_for_qsa = max(hbm_per_block, available_memory - fixed_hbm)
        hbm_max_blocks = max(1, avail_for_qsa // hbm_per_block)

        dva_bytes_budget = max(0, int(dva_pool_gb() * (1024 ** 3)) - 128 * 1024 * 1024)
        dva_max_blocks = max(0, dva_bytes_budget // dva_per_block)
        target_blocks = max(1, req_l1_blocks + dva_max_blocks)

        if hbm_max_blocks < target_blocks:
            logger.warning(
                "Qwen4 QSA Tiered v2: available HBM %.2f GiB constrained pool to %d blocks (< target %d = L1[%d] + L2[%d]; fixed=%.2f GiB). "
                "Consider tuning --kv-cache-memory-bytes or QWEN4_QSA_DVA_HBM_BLOCKS.",
                available_memory / (1024 ** 3),
                hbm_max_blocks,
                target_blocks,
                req_l1_blocks,
                dva_max_blocks,
                fixed_hbm / (1024 ** 3),
            )

        candidate = min(hbm_max_blocks, target_blocks)
        cap_env = int(os.environ.get("QWEN4_QSA_DVA_MAX_BLOCKS", "0"))
        if cap_env > 0:
            candidate = min(candidate, cap_env)

        num_blocks = cc.may_override_num_blocks(vllm_config, candidate)
        if ctx is not None:
            ctx["planned_counts"].add(num_blocks)
        return _build_tiered_kv_cache_config(
            vllm_config, kv_cache_groups, layout1, num_blocks, log_summary=True
        )

    def patched_get_kv_cache_configs(
        vllm_config,
        kv_cache_specs,
        available_memory,
        global_kv_cache_groups,
    ):
        if not is_enabled():
            return orig_get_kv_cache_configs(
                vllm_config, kv_cache_specs, available_memory, global_kv_cache_groups
            )
        pool_bytes = patched_pool_bytes(global_kv_cache_groups)
        budget_counts = (
            {m // pool_bytes for m in available_memory}
            if pool_bytes and pool_bytes > 0
            else set()
        )
        prev_ctx = getattr(_plan_tls, "ctx", None)
        _plan_tls.ctx = {
            "budget_counts": budget_counts,
            "planned_counts": set(),
        }
        try:
            return orig_get_kv_cache_configs(
                vllm_config, kv_cache_specs, available_memory, global_kv_cache_groups
            )
        finally:
            _plan_tls.ctx = prev_ctx

    cc.get_qwen4_exp_pool_bytes_per_block = patched_pool_bytes
    cc.get_qwen4_exp_kv_cache_config = patched_kv_config
    builder_mod.get_qwen4_exp_pool_bytes_per_block = patched_pool_bytes
    builder_mod.get_qwen4_exp_kv_cache_config = patched_kv_config
    planning_mod.get_kv_cache_configs = patched_get_kv_cache_configs
    for mod_name in ("vllm.v1.engine.core", "vllm.v1.core.kv_cache_utils"):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "get_kv_cache_configs"):
            setattr(mod, "get_kv_cache_configs", patched_get_kv_cache_configs)


def _install_coordinator_patch() -> None:
    import vllm.v1.core.kv_cache_coordinator as vllm_coord_mod
    import vllm_ascend.patch.platform.patch_kv_cache_coordinator as pcoord
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.single_type_kv_cache_manager import (
        CrossAttentionManager,
        MambaManager,
        SlidingWindowManager,
    )
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    orig_factory = pcoord.get_kv_cache_coordinator

    def _split_pools_on_coordinator(coord: Any) -> Any:
        has_mamba = any(isinstance(m, MambaManager) for m in coord.single_type_managers)
        has_full = any(
            isinstance(pcoord._manager_spec(g.kv_cache_spec), FullAttentionSpec)
            for g in coord.kv_cache_config.kv_cache_groups
        )
        if not (has_mamba and has_full):
            return coord

        import vllm_ascend.models.qwen4_exp.cache_config as cc

        bp = coord.block_pool
        gdn_blocks = min(gdn_hbm_blocks(), bp.num_gpu_blocks)
        eff_ple_blocks = min(ple_hbm_blocks(), bp.num_gpu_blocks)
        eff_draft_blocks = min(draft_hbm_blocks(), bp.num_gpu_blocks)

        def _make_sub_pool(n_blocks: int) -> BlockPool:
            return BlockPool(
                num_gpu_blocks=n_blocks,
                enable_caching=bp.enable_caching,
                hash_block_size=bp.hash_block_size,
                enable_kv_cache_events=False,
                metrics_collector=None,
                num_hash_lookahead_tokens=getattr(bp, "num_hash_lookahead_tokens", 0),
            )

        gdn_pool = _make_sub_pool(gdn_blocks)
        coord.gdn_block_pool = gdn_pool
        gdn_gids: set[int] = set()
        ple_pools: dict[int, BlockPool] = {}
        draft_pools: dict[int, BlockPool] = {}

        for gid, (mgr, grp) in enumerate(zip(coord.single_type_managers, coord.kv_cache_config.kv_cache_groups)):
            mgr_spec = pcoord._manager_spec(grp.kv_cache_spec)
            if isinstance(mgr, MambaManager):
                ln = grp.layer_names[0] if grp.layer_names else ""
                role = cc._classify_spec(ln, mgr_spec, getattr(grp, "is_eagle_group", False))
                if role == cc.PLE:
                    p = _make_sub_pool(eff_ple_blocks)
                    ple_pools[gid] = p
                    mgr.block_pool = p
                    mgr.null_block = p.null_block
                else:
                    mgr.block_pool = gdn_pool
                    mgr.null_block = gdn_pool.null_block
                    gdn_gids.add(gid)
            elif isinstance(mgr, SlidingWindowManager) or _is_draft_swa_spec(mgr_spec):
                # Each DFlash2 draft layer has its own independent HBM slab, so each gets its own BlockPool!
                p = _make_sub_pool(eff_draft_blocks)
                draft_pools[gid] = p
                mgr.block_pool = p
                mgr.null_block = p.null_block

        coord.ple_block_pools = ple_pools
        coord.draft_block_pools = draft_pools

        block_obj_to_pool: dict[int, BlockPool] = {id(b): gdn_pool for b in gdn_pool.blocks}
        for p in ple_pools.values():
            for b in p.blocks:
                block_obj_to_pool[id(b)] = p
        for p in draft_pools.values():
            for b in p.blocks:
                block_obj_to_pool[id(b)] = p

        orig_bp_free_blocks = bp.free_blocks

        def _routed_free_blocks(ordered_blocks):
            qsa_blks = []
            by_pool: dict[int, tuple[BlockPool, list[Any]]] = {}
            for blk in ordered_blocks:
                owner_pool = block_obj_to_pool.get(id(blk))
                if owner_pool is None:
                    qsa_blks.append(blk)
                else:
                    pid = id(owner_pool)
                    entry = by_pool.get(pid)
                    if entry is None:
                        by_pool[pid] = (owner_pool, [blk])
                    else:
                        entry[1].append(blk)
            if qsa_blks:
                orig_bp_free_blocks(qsa_blks)
            for owner_pool, blks in by_pool.values():
                owner_pool.free_blocks(blks)

        bp.free_blocks = _routed_free_blocks

        eff_l1 = min(hbm_l1_blocks(), bp.num_gpu_blocks)
        if 0 < eff_l1 < bp.num_gpu_blocks:
            from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue

            class TieredFreeBlockQueue:
                """O(1) two-tier free queue: L1 HBM blocks (< eff_l1) always allocate first."""

                def __init__(self, blocks, hbm_cut: int) -> None:
                    self.hbm_cut = hbm_cut
                    self.l1 = FreeKVCacheBlockQueue([b for b in blocks if b.block_id < hbm_cut])
                    self.l2 = FreeKVCacheBlockQueue([b for b in blocks if b.block_id >= hbm_cut])

                @property
                def num_free_blocks(self) -> int:
                    return self.l1.num_free_blocks + self.l2.num_free_blocks

                def _tier(self, block):
                    return self.l1 if block.block_id < self.hbm_cut else self.l2

                def popleft(self):
                    return self.l1.popleft() if self.l1.num_free_blocks > 0 else self.l2.popleft()

                def popleft_n(self, n: int):
                    if n <= 0:
                        return []
                    t1 = min(n, self.l1.num_free_blocks)
                    ret = self.l1.popleft_n(t1) if t1 > 0 else []
                    rem = n - t1
                    if rem > 0:
                        ret.extend(self.l2.popleft_n(rem))
                    return ret

                def remove(self, block) -> None:
                    self._tier(block).remove(block)

                def append(self, block) -> None:
                    self._tier(block).append(block)

                def append_n(self, blocks) -> None:
                    b1 = [b for b in blocks if b.block_id < self.hbm_cut]
                    b2 = [b for b in blocks if b.block_id >= self.hbm_cut]
                    if b1:
                        self.l1.append_n(b1)
                    if b2:
                        self.l2.append_n(b2)

                def prepend_n(self, blocks) -> None:
                    b1 = [b for b in blocks if b.block_id < self.hbm_cut]
                    b2 = [b for b in blocks if b.block_id >= self.hbm_cut]
                    if b1:
                        self.l1.prepend_n(b1)
                    if b2:
                        self.l2.prepend_n(b2)

                def get_all_free_blocks(self):
                    return self.l1.get_all_free_blocks() + self.l2.get_all_free_blocks()

                def iter_blocks_after(self, cursor):
                    if cursor is None:
                        yield from self.l1.iter_blocks_after(None)
                        yield from self.l2.iter_blocks_after(None)
                    elif cursor.block_id < self.hbm_cut:
                        yield from self.l1.iter_blocks_after(cursor)
                        yield from self.l2.iter_blocks_after(None)
                    else:
                        yield from self.l2.iter_blocks_after(cursor)

            all_free = bp.free_block_queue.get_all_free_blocks()
            bp.free_block_queue = TieredFreeBlockQueue(all_free, eff_l1)

        logger.info(
            "QSA Tiered v2 coordinator split: QSA pool=%d (L1=%d, L2=%d), GDN pool=%d (groups=%s), "
            "PLE pools=%dx%d (groups=%s), DraftSWA pools=%dx%d (groups=%s)",
            bp.num_gpu_blocks,
            eff_l1,
            bp.num_gpu_blocks - eff_l1,
            gdn_blocks,
            tuple(sorted(gdn_gids)),
            len(ple_pools),
            eff_ple_blocks if ple_pools else 0,
            tuple(sorted(ple_pools)),
            len(draft_pools),
            eff_draft_blocks if draft_pools else 0,
            tuple(sorted(draft_pools)),
        )

        def _wrapped_get_num_blocks_to_allocate(
            request_id: str,
            num_tokens: int,
            new_computed_blocks,
            num_encoder_tokens: int,
            total_computed_tokens: int,
            num_local_computed_tokens: int,
            num_tokens_main_model: int,
            apply_admission_cap: bool = False,
            prefill_end: int = 0,
        ) -> int:
            if getattr(coord, "retention_interval", None) != 0:
                prefill_end = 0
            qsa_needed = 0
            gdn_needed = 0
            for i, manager in enumerate(coord.single_type_managers):
                if isinstance(manager, CrossAttentionManager):
                    need = manager.get_num_blocks_to_allocate(
                        request_id,
                        num_encoder_tokens,
                        [],
                        0,
                        0,
                        num_encoder_tokens,
                        apply_admission_cap=apply_admission_cap,
                    )
                else:
                    need = manager.get_num_blocks_to_allocate(
                        request_id,
                        num_tokens,
                        new_computed_blocks[i],
                        total_computed_tokens,
                        num_local_computed_tokens,
                        num_tokens_main_model,
                        apply_admission_cap=apply_admission_cap,
                        prefill_end=prefill_end,
                    )
                if i in gdn_gids:
                    gdn_needed += need
                elif i in ple_pools:
                    if need > ple_pools[i].get_num_free_blocks():
                        return bp.num_gpu_blocks + 1
                elif i in draft_pools:
                    if need > draft_pools[i].get_num_free_blocks():
                        return bp.num_gpu_blocks + 1
                else:
                    qsa_needed += need
            if gdn_needed > gdn_pool.get_num_free_blocks():
                return bp.num_gpu_blocks + 1
            return qsa_needed

        coord.get_num_blocks_to_allocate = _wrapped_get_num_blocks_to_allocate

        if hasattr(coord, "attention_groups") and bp.enable_caching:
            def _make_flch_wrapper(orig_fn):
                def _wrapped(block_hashes, max_cache_hit_length):
                    orig_mamba_fn = MambaManager.find_longest_cache_hit
                    orig_swa_fn = SlidingWindowManager.find_longest_cache_hit

                    def _dispatch_per_pool(orig_cls_fn, cls, pool_map, fallback_pool, args, kwargs):
                        if kwargs.get("block_pool") is not bp:
                            return orig_cls_fn.__func__(cls, *args, **kwargs)
                        gids = kwargs.get("kv_cache_group_ids")
                        if not gids:
                            kwargs["block_pool"] = fallback_pool
                            return orig_cls_fn.__func__(cls, *args, **kwargs)
                        # Group gids by their owning BlockPool (preserving order)
                        if all(pool_map.get(g, fallback_pool) is pool_map.get(gids[0], fallback_pool) for g in gids):
                            kwargs["block_pool"] = pool_map.get(gids[0], fallback_pool)
                            return orig_cls_fn.__func__(cls, *args, **kwargs)
                        cur_max = kwargs["max_length"]
                        while True:
                            per_blocks = []
                            min_len = cur_max
                            for g in gids:
                                sub_kw = dict(
                                    kwargs,
                                    kv_cache_group_ids=(g,),
                                    block_pool=pool_map.get(g, fallback_pool),
                                    max_length=cur_max,
                                )
                                res_blks, res_len = orig_cls_fn.__func__(cls, *args, **sub_kw)
                                per_blocks.append(res_blks[0])
                                if res_len < min_len:
                                    min_len = res_len
                            if min_len == cur_max or min_len == 0:
                                return tuple(per_blocks), min_len
                            cur_max = min_len

                    @classmethod  # type: ignore[misc]
                    def _mamba_redirect(cls, *args, **kwargs):
                        return _dispatch_per_pool(orig_mamba_fn, cls, ple_pools, gdn_pool, args, kwargs)

                    @classmethod  # type: ignore[misc]
                    def _swa_redirect(cls, *args, **kwargs):
                        return _dispatch_per_pool(orig_swa_fn, cls, draft_pools, bp, args, kwargs)

                    MambaManager.find_longest_cache_hit = _mamba_redirect  # type: ignore[assignment]
                    if draft_pools:
                        SlidingWindowManager.find_longest_cache_hit = _swa_redirect  # type: ignore[assignment]
                    try:
                        return orig_fn(block_hashes, max_cache_hit_length)
                    finally:
                        MambaManager.find_longest_cache_hit = orig_mamba_fn  # type: ignore[assignment]
                        if draft_pools:
                            SlidingWindowManager.find_longest_cache_hit = orig_swa_fn  # type: ignore[assignment]

                return _wrapped

            coord.find_longest_cache_hit = _make_flch_wrapper(coord.find_longest_cache_hit)
            if hasattr(coord, "find_longest_cache_hit_per_group"):
                coord.find_longest_cache_hit_per_group = _make_flch_wrapper(coord.find_longest_cache_hit_per_group)

        return coord

    def patched_get_kv_cache_coordinator(*args, **kwargs):
        coord = orig_factory(*args, **kwargs)
        if is_enabled():
            return _split_pools_on_coordinator(coord)
        return coord

    pcoord.get_kv_cache_coordinator = patched_get_kv_cache_coordinator
    vllm_coord_mod.get_kv_cache_coordinator = patched_get_kv_cache_coordinator
    km = sys.modules.get("vllm.v1.core.kv_cache_manager")
    if km is not None:
        km.get_kv_cache_coordinator = patched_get_kv_cache_coordinator


def _install_attn_utils_patch() -> None:
    import vllm_ascend.models.qwen4_exp.cache_config as cc
    import vllm_ascend.worker.v2.attn_utils as au
    from vllm.utils.torch_utils import get_dtype_size
    from vllm.v1.kv_cache_interface import AttentionSpec, FullAttentionSpec, MambaSpec

    orig_alloc = au._allocate_kv_cache
    orig_reshape = au._reshape_kv_cache_v2

    def patched_allocate_kv_cache(kv_cache_config, shared_layers=None, device=None, *args, **kwargs):
        if not is_enabled():
            return orig_alloc(kv_cache_config, shared_layers=shared_layers, device=device, *args, **kwargs)

        qwen4_layout = cc.build_qwen4_kv_cache_layout(
            kv_cache_config.kv_cache_groups,
            kv_cache_config.num_blocks,
        )
        if qwen4_layout is None:
            return orig_alloc(kv_cache_config, shared_layers=shared_layers, device=device, *args, **kwargs)

        global _OFFLOAD_INITIALIZED
        from memfabric_hybrid import offload

        num_blocks = kv_cache_config.num_blocks
        eff_gdn_blocks = min(gdn_hbm_blocks(), num_blocks)
        eff_ple_blocks = min(ple_hbm_blocks(), num_blocks)
        eff_draft_blocks = min(draft_hbm_blocks(), num_blocks)
        eff_l1_blocks = min(hbm_l1_blocks(), num_blocks)
        eff_dva_blocks = max(0, num_blocks - eff_l1_blocks)
        alignment = 2 * 1024 * 1024
        mode = kv_mode()
        mode_name, _, _ = kv_mode_chunk_bytes(mode)

        r0 = qwen4_layout.region("r0")
        r1 = qwen4_layout.region("r1")
        r2 = qwen4_layout.region("r2")
        r4 = qwen4_layout.region("r4")
        r5 = qwen4_layout.region("r5")

        qsa_main_owners = sorted(
            [o for o in qwen4_layout.owners if o.role == cc.QSA_MAIN],
            key=lambda o: o.slot,
        )
        num_qsa_layers = len(qsa_main_owners)
        assert num_qsa_layers > 0
        qsa_spec = qsa_main_owners[0].spec
        qsa_block_size = int(qsa_spec.block_size)
        l1_k_tok_b, l1_v_tok_b, k_tok_b, v_tok_b = qsa_main_tier_token_bytes(qsa_spec, mode)
        l1_k_blk_b = qsa_block_size * l1_k_tok_b
        l1_v_blk_b = qsa_block_size * l1_v_tok_b
        k_blk_b = qsa_block_size * k_tok_b
        v_blk_b = qsa_block_size * v_tok_b
        kv_blk_b = k_blk_b + v_blk_b

        layer_dva_bytes = eff_dva_blocks * kv_blk_b
        total_dva_bytes = num_qsa_layers * layer_dva_bytes

        # 1. Initialize L2 Host DRAM DVA slab (compressed!)
        dev_idx = torch_npu.npu.current_device()
        host_dva_base = 0
        host_slab = None
        if total_dva_bytes > 0:
            reserve_bytes = math.ceil((total_dva_bytes + 64 * 1024 * 1024) / (1024 ** 3)) * (1024 ** 3)
            if not _OFFLOAD_INITIALIZED:
                cfg = offload.OffloadConfig()
                cfg.device_id = dev_idx
                cfg.reserve_size = reserve_bytes
                cfg.alloc_size = reserve_bytes
                cfg.world_size = 1
                cfg.rank_id = 0
                cfg.scene = offload.Scene.LOCAL
                rc = offload.initialize(cfg)
                if rc != 0:
                    raise RuntimeError(
                        f"QSA Host-DRAM DVA memfabric offload.initialize failed (rc={rc}) for "
                        f"{reserve_bytes / (1024**3):.1f} GiB on device {dev_idx}. "
                        "Ensure /proc/sys/vm/nr_hugepages is large enough for TP_SIZE * QWEN4_QSA_DVA_GB!"
                    )
                _OFFLOAD_INITIALIZED = True

            host_slab = offload.empty([total_dva_bytes], dtype=torch.uint8, pin_memory=True)
            _HOST_SLAB_REFS.append(host_slab)
            host_dva_base = offload.get_dva(host_slab.data_ptr())
            if not host_dva_base:
                raise RuntimeError("MemFabric offload.get_dva returned 0 for QSA Host DRAM slab!")
            if eff_l1_blocks == 0:
                for i in range(num_qsa_layers):
                    off = i * layer_dva_bytes
                    host_slab[off : off + kv_blk_b].zero_()

        # 2. Allocate L1 HBM backing for QSA_MAIN hot tier (BF16 in pure/hybrid modes, compressed in modes 1..3)
        l1_k_bytes = eff_l1_blocks * l1_k_blk_b
        l1_v_bytes = eff_l1_blocks * l1_v_blk_b
        l1_k_aligned = round_up(l1_k_bytes, qwen4_layout.alignment) if eff_l1_blocks > 0 else 0
        l1_v_aligned = round_up(l1_v_bytes, qwen4_layout.alignment) if eff_l1_blocks > 0 else 0
        l1_layer_stride = l1_k_aligned + l1_v_aligned
        l1_hbm_backing = (
            au._allocate_int8_cache_tensor(num_qsa_layers * l1_layer_stride, alignment, device)
            if eff_l1_blocks > 0
            else None
        )

        # 3. Compact HBM allocation for QSA_RAW (r4) + QSA_COMPRESSED (r5)
        r4_bytes = round_up(num_blocks * r4.page_size_bytes, qwen4_layout.alignment)
        r5_bytes = round_up(num_blocks * r5.page_size_bytes, qwen4_layout.alignment)
        r45_slot_stride = round_up(r4_bytes + r5_bytes, qwen4_layout.alignment)
        r45_backing = au._allocate_int8_cache_tensor(
            qwen4_layout.slot_count * r45_slot_stride, alignment, device
        )

        # 4. Compact HBM allocation for GDN (r1 + r2 [+ r3]) bounded to eff_gdn_blocks (zero r0 dead padding!)
        gdn_r1_off, gdn_r2_off, gdn_r3_off, gdn_page_bytes = _compact_gdn_layout(qwen4_layout)
        gdn_group_counts = Counter(o.group_id for o in qwen4_layout.owners if o.role == cc.GDN)
        gdn_slot_count = max(gdn_group_counts.values(), default=0)
        gdn_slot_stride = round_up(eff_gdn_blocks * gdn_page_bytes, qwen4_layout.alignment)
        gdn_backing = au._allocate_int8_cache_tensor(
            gdn_slot_count * gdn_slot_stride, alignment, device
        )

        kv_cache_raw_tensors: dict[str, torch.Tensor] = {}
        qsa_slot_by_name = {o.layer_name: idx for idx, o in enumerate(qsa_main_owners)}
        draft_swa_total_bytes = 0

        for owner in qwen4_layout.owners:
            ln = owner.layer_name
            if owner.role == cc.QSA_MAIN:
                layer_idx = qsa_slot_by_name[ln]
                if l1_hbm_backing is not None:
                    kv_cache_raw_tensors[ln] = l1_hbm_backing
                else:
                    kv_cache_raw_tensors[ln] = torch.zeros(262144, dtype=torch.int8, device=device)
                _DVA_ALLOC_META[ln] = {
                    "role": cc.QSA_MAIN,
                    "kv_mode": mode,
                    "dva_base": (host_dva_base + layer_idx * layer_dva_bytes) if total_dva_bytes > 0 else 0,
                    "num_blocks": num_blocks,
                    "l1_blocks": eff_l1_blocks,
                    "l1_k_offset": layer_idx * l1_layer_stride,
                    "l1_k_bytes": l1_k_bytes,
                    "l1_v_offset": layer_idx * l1_layer_stride + l1_k_aligned,
                    "l1_v_bytes": l1_v_bytes,
                    "l1_k_tok_bytes": l1_k_tok_b,
                    "l1_v_tok_bytes": l1_v_tok_b,
                    "k_tok_bytes": k_tok_b,
                    "v_tok_bytes": v_tok_b,
                    "block_size": qsa_block_size,
                    "host_slab_slice": (
                        host_slab[layer_idx * layer_dva_bytes : (layer_idx + 1) * layer_dva_bytes]
                        .view(eff_dva_blocks, qsa_block_size // 4, 4 * (k_tok_b + v_tok_b))
                        if (host_slab is not None and eff_dva_blocks > 0)
                        else None
                    ),
                }
            elif owner.role == cc.QSA_RAW:
                kv_cache_raw_tensors[ln] = r45_backing
                _DVA_ALLOC_META[ln] = {
                    "role": cc.QSA_RAW,
                    "offset": owner.slot * r45_slot_stride,
                    "num_blocks": num_blocks,
                    "page_size_bytes": r4.page_size_bytes,
                }
            elif owner.role == cc.QSA_COMPRESSED:
                kv_cache_raw_tensors[ln] = r45_backing
                _DVA_ALLOC_META[ln] = {
                    "role": cc.QSA_COMPRESSED,
                    "offset": owner.slot * r45_slot_stride + r4_bytes,
                    "num_blocks": num_blocks,
                    "page_size_bytes": r5.page_size_bytes,
                }
            elif owner.role == cc.GDN:
                kv_cache_raw_tensors[ln] = gdn_backing
                _DVA_ALLOC_META[ln] = {
                    "role": cc.GDN,
                    "offset": owner.slot * gdn_slot_stride,
                    "r1_off": gdn_r1_off,
                    "r2_off": gdn_r2_off,
                    "r3_off": gdn_r3_off,
                    "block_stride": gdn_page_bytes,
                    "num_blocks": eff_gdn_blocks,
                }
            elif owner.role == cc.PLE:
                size = owner.spec.state_content_size_bytes
                kv_cache_raw_tensors[ln] = au._allocate_int8_cache_tensor(
                    eff_ple_blocks * size, alignment, device
                )
                _DVA_ALLOC_META[ln] = {
                    "role": cc.PLE,
                    "num_blocks": eff_ple_blocks,
                }
            elif owner.role == cc.HIDDEN:
                is_draft_swa = _is_draft_swa_spec(owner.spec)
                page_bytes = _draft_swa_page_bytes(owner) if is_draft_swa else cc._private_page_bytes(owner)
                n_priv = eff_draft_blocks if is_draft_swa else num_blocks
                alloc_bytes = n_priv * page_bytes
                if is_draft_swa:
                    draft_swa_total_bytes += alloc_bytes
                kv_cache_raw_tensors[ln] = au._allocate_int8_cache_tensor(
                    alloc_bytes, alignment, device
                )
                _DVA_ALLOC_META[ln] = {
                    "role": cc.HIDDEN,
                    "is_draft_swa": is_draft_swa,
                    "num_blocks": n_priv,
                    "page_stride_bytes": page_bytes,
                }

        logger.info_once(
            "Allocated QSA Tiered v2 [%s] on dev %d: L1 HBM[%d]=%.2f GiB, L2 DVA[%d]=%.2f GiB (base=%s, %d layers), "
            "HBM r4+r5=%.2f GiB, HBM GDN[%d]=%.2f GiB, HBM DraftSWA[%d]=%.2f GiB",
            mode_name,
            dev_idx,
            eff_l1_blocks,
            (l1_hbm_backing.numel() / (1024 ** 3)) if l1_hbm_backing is not None else 0.0,
            eff_dva_blocks,
            total_dva_bytes / (1024 ** 3),
            hex(host_dva_base),
            num_qsa_layers,
            r45_backing.numel() / (1024 ** 3),
            eff_gdn_blocks,
            gdn_backing.numel() / (1024 ** 3),
            eff_draft_blocks if draft_swa_total_bytes > 0 else 0,
            draft_swa_total_bytes / (1024 ** 3),
        )
        return kv_cache_raw_tensors

    def patched_reshape_kv_cache_v2(
        attn_groups,
        kv_cache_raw_tensors,
        cache_dtype,
        kernel_block_sizes,
        shared_kv_cache_layers,
        kv_cache_config=None,
    ):
        if not is_enabled() or not _DVA_ALLOC_META:
            return orig_reshape(
                attn_groups=attn_groups,
                kv_cache_raw_tensors=kv_cache_raw_tensors,
                cache_dtype=cache_dtype,
                kernel_block_sizes=kernel_block_sizes,
                shared_kv_cache_layers=shared_kv_cache_layers,
                kv_cache_config=kv_cache_config,
            )

        layer_kv_cache_spec = au._get_layer_kv_cache_specs(kv_cache_config)
        kv_caches: dict[str, Any] = {}

        for group in attn_groups:
            if group.kv_cache_group_id >= len(kernel_block_sizes):
                continue
            group_spec = group.kv_cache_spec
            selected_kbs = (
                group.kernel_block_size
                if group.kernel_block_size is not None
                else kernel_block_sizes[group.kv_cache_group_id]
            )
            kernel_block_size = selected_kbs
            if isinstance(group_spec, AttentionSpec) and group_spec.num_states != group_spec.block_size:
                kernel_block_size = (
                    group_spec.get_num_kernel_states(selected_kbs)
                    if getattr(group_spec, "indexes_kv_by_block_stride", False)
                    else group_spec.num_states
                )

            for layer_name in group.layer_names:
                if layer_name in shared_kv_cache_layers:
                    continue
                kv_cache_spec = layer_kv_cache_spec[layer_name]
                meta = _DVA_ALLOC_META.get(layer_name)
                if meta is None:
                    raise RuntimeError(f"Missing QSA DVA v2 allocation metadata for layer {layer_name}")
                raw_slab = kv_cache_raw_tensors[layer_name]
                role = meta["role"]

                if role == cc.QSA_MAIN:
                    assert isinstance(kv_cache_spec, FullAttentionSpec)
                    mode = int(meta["kv_mode"])
                    kernel_pages = kv_cache_spec.block_size // kernel_block_size
                    max_phys_pages = meta["num_blocks"] * kernel_pages
                    l1_blocks = int(meta.get("l1_blocks", 0))
                    hbm_phys_pages = l1_blocks * kernel_pages
                    if hbm_phys_pages > 0:
                        k_off = int(meta["l1_k_offset"])
                        k_bytes = int(meta["l1_k_bytes"])
                        v_off = int(meta["l1_v_offset"])
                        v_bytes = int(meta["l1_v_bytes"])
                        if l1_is_bf16(mode):
                            hbm_k = (
                                raw_slab[k_off : k_off + k_bytes]
                                .view(kv_cache_spec.dtype)
                                .view(hbm_phys_pages, kernel_block_size, kv_cache_spec.num_kv_heads, kv_cache_spec.head_size)
                            )
                            hbm_v = (
                                raw_slab[v_off : v_off + v_bytes]
                                .view(kv_cache_spec.dtype)
                                .view(hbm_phys_pages, kernel_block_size, kv_cache_spec.num_kv_heads, kv_cache_spec.head_size_v)
                            )
                            hbm_k[:kernel_pages].zero_()
                            hbm_v[:kernel_pages].zero_()
                        else:
                            hbm_k = raw_slab[k_off : k_off + k_bytes].view(torch.uint8)
                            hbm_v = raw_slab[v_off : v_off + v_bytes].view(torch.uint8)
                            hbm_k[: kernel_pages * kernel_block_size * int(meta["l1_k_tok_bytes"])].zero_()
                            hbm_v[: kernel_pages * kernel_block_size * int(meta["l1_v_tok_bytes"])].zero_()
                        QSA_DVA_REGISTRY[hbm_k.data_ptr()] = DvaLayerInfo(
                            dva_base=meta["dva_base"],
                            max_phys_pages=max_phys_pages,
                            num_kv_heads=kv_cache_spec.num_kv_heads,
                            head_dim=kv_cache_spec.head_size,
                            kv_mode=mode,
                            hbm_k=hbm_k,
                            hbm_v=hbm_v,
                            hbm_k_addr=hbm_k.data_ptr(),
                            hbm_v_addr=hbm_v.data_ptr(),
                            hbm_phys_pages=hbm_phys_pages,
                            l1_blocks=l1_blocks,
                            block_size=int(meta["block_size"]),
                            l1_k_tok_bytes=int(meta["l1_k_tok_bytes"]),
                            l1_v_tok_bytes=int(meta["l1_v_tok_bytes"]),
                            k_tok_bytes=int(meta["k_tok_bytes"]),
                            v_tok_bytes=int(meta["v_tok_bytes"]),
                            host_slab=meta.get("host_slab_slice"),
                        )
                        _QSA_MAIN_V_PTRS.add(hbm_v.data_ptr())
                        kv_caches[layer_name] = (hbm_k, hbm_v)
                    else:
                        dummy_k = torch.zeros(
                            (1, kernel_block_size, kv_cache_spec.num_kv_heads, kv_cache_spec.head_size),
                            dtype=kv_cache_spec.dtype,
                            device=raw_slab.device,
                        )
                        dummy_v = torch.zeros(
                            (1, kernel_block_size, kv_cache_spec.num_kv_heads, kv_cache_spec.head_size_v),
                            dtype=kv_cache_spec.dtype,
                            device=raw_slab.device,
                        )
                        QSA_DVA_REGISTRY[dummy_k.data_ptr()] = DvaLayerInfo(
                            dva_base=meta["dva_base"],
                            max_phys_pages=max_phys_pages,
                            num_kv_heads=kv_cache_spec.num_kv_heads,
                            head_dim=kv_cache_spec.head_size,
                            kv_mode=mode,
                            l1_blocks=0,
                            block_size=int(meta["block_size"]),
                            l1_k_tok_bytes=int(meta["l1_k_tok_bytes"]),
                            l1_v_tok_bytes=int(meta["l1_v_tok_bytes"]),
                            k_tok_bytes=int(meta["k_tok_bytes"]),
                            v_tok_bytes=int(meta["v_tok_bytes"]),
                            host_slab=meta.get("host_slab_slice"),
                        )
                        _QSA_MAIN_V_PTRS.add(dummy_v.data_ptr())
                        kv_caches[layer_name] = (dummy_k, dummy_v)
                elif role in (cc.QSA_RAW, cc.QSA_COMPRESSED):
                    assert isinstance(kv_cache_spec, AttentionSpec)
                    storage_block_size = kv_cache_spec.block_size if role == cc.QSA_RAW else kv_cache_spec.num_states
                    num_view_blocks = meta["num_blocks"]
                    if role == cc.QSA_COMPRESSED:
                        kernel_pages = kv_cache_spec.block_size // selected_kbs
                        num_view_blocks *= kernel_pages
                        storage_block_size = kv_cache_spec.get_num_kernel_states(selected_kbs)
                    kv_caches[layer_name] = cc.make_slab_view(
                        raw_slab,
                        dtype=kv_cache_spec.dtype,
                        num_blocks=num_view_blocks,
                        item_shape=(
                            kv_cache_spec.num_kv_heads,
                            storage_block_size,
                            kv_cache_spec.head_size,
                        ),
                        storage_offset=meta["offset"],
                    ).transpose(1, 2)
                elif role == cc.GDN:
                    assert isinstance(kv_cache_spec, MambaSpec)
                    gdn_offs = (
                        (meta["r1_off"], meta["r2_off"], meta["r3_off"])
                        if len(kv_cache_spec.shapes) == 3
                        else (meta["r1_off"], meta["r2_off"])
                    )
                    kv_caches[layer_name] = [
                        cc.make_slab_view(
                            raw_slab,
                            dtype=dtype,
                            num_blocks=meta["num_blocks"],
                            item_shape=tuple(shape),
                            storage_offset=meta["offset"] + off,
                            block_stride=meta["block_stride"],
                        )
                        for shape, dtype, off in zip(
                            kv_cache_spec.shapes,
                            kv_cache_spec.dtypes,
                            gdn_offs,
                        )
                    ]
                elif role == cc.PLE:
                    assert isinstance(kv_cache_spec, MambaSpec)
                    kv_caches[layer_name] = [
                        cc.make_slab_view(
                            raw_slab,
                            dtype=kv_cache_spec.dtypes[0],
                            num_blocks=meta["num_blocks"],
                            item_shape=tuple(kv_cache_spec.shapes[0]),
                            storage_offset=0,
                        )
                    ]
                elif role == cc.HIDDEN:
                    if meta.get("is_draft_swa", False) and isinstance(kv_cache_spec, AttentionSpec):
                        # DFlash2 sliding-window draft layers require standard 4D K/V tuple for FA3!
                        page_stride_bytes = int(meta["page_stride_bytes"])
                        n_draft_blocks = int(meta["num_blocks"])
                        num_blocks_per_kv_block = kv_cache_spec.num_states // kernel_block_size
                        kernel_num_blocks = n_draft_blocks * num_blocks_per_kv_block
                        kv_cache_shape = group.backend.get_kv_cache_shape(
                            kernel_num_blocks,
                            kernel_block_size,
                            kv_cache_spec.num_kv_heads,
                            kv_cache_spec.head_size,
                            (getattr(kv_cache_spec, "cache_dtype_str", None) or "auto")
                            if getattr(kv_cache_spec, "is_draft", False)
                            else cache_dtype,
                        )
                        k_cache, v_cache = au._reshape_combined_attention_kv_cache(
                            raw_slab,
                            kv_cache_shape,
                            kv_cache_spec.dtype,
                            page_stride_bytes,
                            num_blocks_per_kv_block,
                        )
                        kv_caches[layer_name] = (k_cache, v_cache)
                    else:
                        kv_caches[layer_name] = raw_slab.view(kv_cache_spec.dtype).view(
                            meta["num_blocks"], kv_cache_spec.block_size, -1
                        )

                # Record group -> pool_kind and tensor -> (pool_kind, pool_num_blocks)
                if role == cc.GDN:
                    pool_kind = "gdn"
                elif role == cc.PLE:
                    pool_kind = f"ple_{group.kv_cache_group_id}"
                elif role == cc.HIDDEN and meta.get("is_draft_swa", False):
                    pool_kind = f"draft_swa_{group.kv_cache_group_id}"
                else:
                    pool_kind = "qsa"
                _GROUP_POOL_KIND[group.kv_cache_group_id] = pool_kind
                _POOL_NUM_BLOCKS[pool_kind] = int(meta["num_blocks"])
                entry = kv_caches[layer_name]
                t_list = (entry,) if isinstance(entry, torch.Tensor) else entry
                for t in t_list:
                    if isinstance(t, torch.Tensor):
                        _TENSOR_POOL_META[t.data_ptr()] = (pool_kind, int(meta["num_blocks"]))

        for layer_name, target_layer_name in shared_kv_cache_layers.items():
            kv_caches[layer_name] = kv_caches[target_layer_name]
        return kv_caches

    au._allocate_kv_cache = patched_allocate_kv_cache
    au._reshape_kv_cache_v2 = patched_reshape_kv_cache_v2


def _install_input_adapter_patch() -> None:
    """Prepare GBSA metadata ONCE per decode step for the compact DVA scratch geometry."""
    import vllm_ascend.models.qwen4_exp.input_adapter as ia_mod
    from vllm_ascend.ops.gbsa import generic_block_sparse_attention_metadata

    orig_prepare_gbsa = ia_mod.Qwen4ExpPreparedInputAdapter._prepare_gbsa

    def patched_prepare_gbsa(self, layer, main, raw, *, full_graph, prepared_this_step):
        if not is_enabled():
            return orig_prepare_gbsa(self, layer, main, raw, full_graph=full_graph, prepared_this_step=prepared_this_step)
        live_rows = int(main.num_actual_tokens)
        rows = int(raw.token_to_req.shape[0]) if full_graph else live_rows
        chunk_rows = max_scratch_rows()
        if rows == 0 or (not full_graph and rows > chunk_rows):
            main.qsa_gbsa_metadata = None
            return
        requests = int(raw.seq_lens.shape[0])
        token_to_req = raw.token_to_req[:rows].to(torch.int64)
        positions = raw.logical_positions[:rows]
        visible = torch.minimum(
            positions.add(1).clamp_min(0),
            raw.seq_lens[token_to_req],
        ).to(torch.int32)
        max_groups = int(layer.indexer.token_topk // layer.indexer.compress_ratio)
        counts = visible.floor_divide(4).clamp_max(max_groups)
        sc_visible = counts * 4 + visible.remainder(4)
        num_kv_heads = int(layer.num_kv_heads)
        sppr = scratch_pages_per_row()
        signature = (
            "gbsa_dva_v2",
            int(layer.num_heads),
            num_kv_heads,
            int(layer.head_dim),
            max_groups,
            requests,
            rows,
            sppr,
            chunk_rows,
            ia_mod._tensor_storage_signature(raw.token_to_req[:rows]),
            ia_mod._tensor_storage_signature(positions),
            ia_mod._tensor_storage_signature(raw.seq_lens),
        )
        prepared = prepared_this_step.get(signature)
        if prepared is not None:
            main.qsa_gbsa_metadata = prepared
            return

        def _build_gbsa_chunk(c_counts, c_visible, c_sig):
            c_rows = int(c_counts.shape[0])
            sparse_count = c_counts.unsqueeze(0).expand(num_kv_heads, -1).contiguous()
            sparse_idx = torch.zeros((num_kv_heads, c_rows, max_groups), dtype=torch.int32, device=positions.device)
            cu_q = torch.arange(c_rows + 1, dtype=torch.int64, device=positions.device)
            generated = generic_block_sparse_attention_metadata(
                sparse_idx,
                sparse_count,
                int(layer.num_heads),
                num_kv_heads,
                int(layer.head_dim),
                [1, 4],
                max_seqlen_q=1,
                max_seqlen_kv=int(sppr * 128),
                cu_seqlens_q=cu_q,
                seqused_kv=c_visible,
                layout_q="TND",
                layout_kv="PA_BBND",
                layout_sparse_pattern=4,
                mask_mode=1,
                quant_mode=0,
                softmax_precision=0,
                residual_block_mode=1,
                is_consistent_topk=False,
            )
            return self._persistent_metadata(c_sig, generated)

        if rows <= chunk_rows:
            main.qsa_gbsa_metadata = _build_gbsa_chunk(counts, sc_visible, signature)
        else:
            chunks = []
            for ci, s in enumerate(range(0, rows, chunk_rows)):
                e = min(s + chunk_rows, rows)
                chunks.append(_build_gbsa_chunk(counts[s:e], sc_visible[s:e], (*signature, ci)))
            main.qsa_gbsa_metadata = tuple(chunks)
        prepared_this_step[signature] = main.qsa_gbsa_metadata

    ia_mod.Qwen4ExpPreparedInputAdapter._prepare_gbsa = patched_prepare_gbsa


def _install_qsa_impl_patch() -> None:
    qsa_dva_ops = _load_qsa_dva_ops()
    import vllm_ascend.models.qwen4_exp.qsa as qsa_mod
    from vllm_ascend.models.qwen4_exp.gbsa_union import (
        UNION_SIZE,
        _run_union_gbsa,
        build_qsa_union_inputs_from_compact,
    )
    from vllm_ascend.ops import gbsa as union_ops
    from vllm_ascend.ops.gbsa import (
        generic_block_sparse_attention,
        generic_block_sparse_attention_metadata,
    )

    orig_update = qsa_mod.AscendQSAImpl.do_kv_cache_update
    orig_dispatch = qsa_mod.AscendQSAImpl._dispatch_qsa

    def _run_dva_decode_span(
        info: DvaLayerInfo,
        scratch: QSADvaScratchPool,
        query: torch.Tensor,
        compact_indices: torch.Tensor,
        block_table: torch.Tensor,
        token_to_req: torch.Tensor,
        logical_positions: torch.Tensor,
        seq_lens: torch.Tensor,
        output: torch.Tensor,
        prepared_metadata: torch.Tensor | None = None,
    ) -> torch.Tensor:
        T = int(query.shape[0])
        if T == 0:
            return output
        if T <= scratch.max_rows:
            n_pages = T * scratch.sppr
            sc_k = scratch.k[:n_pages]
            sc_v = scratch.v[:n_pages]
            sc_sidx = scratch.sparse_idx[:, :T, :]
            sc_scnt = scratch.sparse_count[:, :T]
            sc_vis = scratch.visible_lens[:T]
            qsa_dva_ops.kv_gather_decode(
                compact_indices,
                block_table,
                token_to_req,
                logical_positions,
                seq_lens,
                info.dva_base,
                info.max_phys_pages,
                sc_k,
                sc_v,
                sc_sidx,
                sc_scnt,
                sc_vis,
                scratch.sppr,
                info.hbm_k_addr,
                info.hbm_v_addr,
                info.hbm_phys_pages,
                info.kv_mode,
            )
            num_kv_heads = info.num_kv_heads
            if num_kv_heads > 1:
                s_idx = sc_sidx.expand(num_kv_heads, -1, -1).contiguous()
                s_cnt = sc_scnt.expand(num_kv_heads, -1).contiguous()
            else:
                s_idx = sc_sidx
                s_cnt = sc_scnt
            cu_q = scratch.cu_q[: T + 1]
            common = dict(
                cu_seqlens_q=cu_q,
                seqused_kv=sc_vis,
                layout_q="TND",
                layout_kv="PA_BBND",
                layout_sparse_pattern=4,
                mask_mode=1,
                quant_mode=0,
                softmax_precision=0,
                residual_block_mode=1,
                is_consistent_topk=False,
            )
            metadata = prepared_metadata
            if metadata is None:
                metadata = generic_block_sparse_attention_metadata(
                    s_idx,
                    s_cnt,
                    query.shape[1],
                    num_kv_heads,
                    query.shape[-1],
                    [1, 4],
                    max_seqlen_q=1,
                    max_seqlen_kv=int(scratch.sppr * scratch.page_size),
                    **common,
                )
            result, _ = generic_block_sparse_attention(
                query.contiguous(),
                sc_k,
                sc_v,
                s_idx,
                s_cnt,
                [1, 4],
                metadata=metadata,
                block_table=scratch.bt[:T],
                softmax_scale=query.shape[-1] ** -0.5,
                **common,
            )
            output.copy_(result)
            return output
        # Chunked decode path for batches > max_scratch_rows (ACLGraph-safe via tuple prepared_metadata!)
        meta_chunks = prepared_metadata if isinstance(prepared_metadata, tuple) else None
        for ci, s in enumerate(range(0, T, scratch.max_rows)):
            e = min(s + scratch.max_rows, T)
            c_meta = meta_chunks[ci] if (meta_chunks is not None and ci < len(meta_chunks)) else None
            _run_dva_decode_span(
                info,
                scratch,
                query[s:e],
                compact_indices[s:e],
                block_table,
                token_to_req[s:e],
                logical_positions[s:e],
                seq_lens,
                output[s:e],
                prepared_metadata=c_meta,
            )
        return output

    def _run_dva_union_batch(
        info: DvaLayerInfo,
        scratch: QSADvaScratchPool,
        query_batch: torch.Tensor,
        compact_batch: torch.Tensor,
        batch: Any,
        prepared: Any,
        output_batch: torch.Tensor,
    ) -> None:
        u_idx, u_cnt, u_exact = build_qsa_union_inputs_from_compact(
            compact_batch, prepared.visible_lengths, prepared.group_row_map
        )
        # Zero-copy L1 HBM fast path whenever L1 is uncompressed BF16 (mode 0 or hybrid modes 4..6)!
        if l1_is_bf16(info.kv_mode) and info.hbm_phys_pages > 0 and info.hbm_k is not None and info.hbm_v is not None:
            max_sl = int(prepared.seq_lens.max().item()) if prepared.seq_lens.numel() > 0 else 0
            used_cols = max(1, min(int(prepared.block_table.shape[1]), (max_sl + 127) // 128))
            bt_used = prepared.block_table[:, :used_cols]
            if int(bt_used.max().item()) < info.hbm_phys_pages:
                _run_union_gbsa(
                    union_ops,
                    query_batch,
                    info.hbm_k,
                    info.hbm_v,
                    (u_idx, u_cnt, u_exact),
                    prepared.cu_q,
                    prepared.seq_lens,
                    bt_used.contiguous(),
                    output_batch,
                    max_query_length=prepared.max_query_length,
                )
                return

        q_starts = batch.query_starts
        g_cursor = 0
        for req_local_idx in range(len(q_starts) - 1):
            qs = q_starts[req_local_idx]
            qe = q_starts[req_local_idx + 1]
            q_len = qe - qs
            if q_len <= 0:
                continue
            n_g_req = (q_len + UNION_SIZE - 1) // UNION_SIZE
            req_bt = prepared.block_table[req_local_idx].contiguous()
            req_u_idx = u_idx[:, g_cursor : g_cursor + n_g_req, :]
            req_u_cnt = u_cnt[:, g_cursor : g_cursor + n_g_req]
            req_u_exact = u_exact[:, g_cursor : g_cursor + n_g_req, :]
            g_cursor += n_g_req

            req_sl_val = int(prepared.seq_lens[req_local_idx].item())
            if l1_is_bf16(info.kv_mode) and info.hbm_phys_pages > 0 and info.hbm_k is not None and info.hbm_v is not None:
                req_cols = max(1, min(int(req_bt.numel()), (req_sl_val + 127) // 128))
                if int(req_bt[:req_cols].max().item()) < info.hbm_phys_pages:
                    cu_q_req = torch.tensor([0, q_len], dtype=torch.int64, device=query_batch.device)
                    sl_req = prepared.seq_lens[req_local_idx : req_local_idx + 1].contiguous()
                    _run_union_gbsa(
                        union_ops,
                        query_batch[qs:qe],
                        info.hbm_k,
                        info.hbm_v,
                        (req_u_idx.contiguous(), req_u_cnt.contiguous(), req_u_exact.contiguous()),
                        cu_q_req,
                        sl_req,
                        req_bt[:req_cols].unsqueeze(0).contiguous(),
                        output_batch[qs:qe],
                        max_query_length=q_len,
                    )
                    continue

            # Iterative bounded work stack: frees temporary sort/index tensors before any split
            # or GBSA call so 1M-context prefills with batch=8192 never stack-leak HBM.
            max_init_groups = 512 if req_sl_val <= scratch.total_4tok_groups * 4 else 256
            pending: list[tuple[int, int]] = []
            for start_g in range(0, n_g_req, max_init_groups):
                pending.append((start_g, min(start_g + max_init_groups, n_g_req)))
            pending.reverse()

            while pending:
                g0, g1 = pending.pop()
                sub_u_idx = req_u_idx[:, g0:g1, :]
                valid_mask = sub_u_idx >= 0
                valid_vals = sub_u_idx[valid_mask]
                if valid_vals.numel() == 0:
                    del sub_u_idx, valid_mask, valid_vals
                    continue
                uniq_ids, inv = torch.unique(valid_vals, sorted=True, return_inverse=True)
                n_uniq = int(uniq_ids.numel())
                if n_uniq == 0:
                    del sub_u_idx, valid_mask, valid_vals, uniq_ids, inv
                    continue
                if n_uniq > scratch.total_4tok_groups and (g1 - g0) > 1:
                    del sub_u_idx, valid_mask, valid_vals, uniq_ids, inv
                    mid = (g0 + g1) // 2
                    pending.append((mid, g1))
                    pending.append((g0, mid))
                    continue
                need_pages = (n_uniq + 31) // 32
                sc_k = scratch.k[:need_pages]
                sc_v = scratch.v[:need_pages]
                qsa_dva_ops.kv_gather_flat(
                    uniq_ids.to(torch.int32),
                    req_bt,
                    info.dva_base,
                    info.max_phys_pages,
                    sc_k,
                    sc_v,
                    info.hbm_k_addr,
                    info.hbm_v_addr,
                    info.hbm_phys_pages,
                    info.kv_mode,
                )
                out_u_idx = torch.full_like(sub_u_idx, -1)
                out_u_idx[valid_mask] = inv.to(torch.int32)
                del sub_u_idx, valid_mask, valid_vals, uniq_ids, inv
                q0 = qs + g0 * UNION_SIZE
                q1 = min(qs + g1 * UNION_SIZE, qe)
                sub_q_len = q1 - q0
                cu_q_sub = torch.tensor([0, sub_q_len], dtype=torch.int64, device=query_batch.device)
                sl_sub = torch.tensor([n_uniq * 4], dtype=torch.int32, device=query_batch.device)
                _run_union_gbsa(
                    union_ops,
                    query_batch[q0:q1],
                    sc_k,
                    sc_v,
                    (
                        out_u_idx.contiguous(),
                        req_u_cnt[:, g0:g1].contiguous(),
                        req_u_exact[:, g0:g1, :].contiguous(),
                    ),
                    cu_q_sub,
                    sl_sub,
                    scratch.id_bt_1d[:, :need_pages],
                    output_batch[q0:q1],
                    max_query_length=sub_q_len,
                )
                del out_u_idx, cu_q_sub, sl_sub

    def patched_do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        info = QSA_DVA_REGISTRY.get(kv_cache[0].data_ptr())
        if info is None:
            return orig_update(self, layer, key, value, kv_cache, slot_mapping)
        qsa_dva_ops.kv_store(
            key,
            value,
            slot_mapping.reshape(-1),
            info.dva_base,
            info.max_phys_pages,
            info.hbm_k_addr,
            info.hbm_v_addr,
            info.hbm_phys_pages,
            info.kv_mode,
        )

    def patched_dispatch_qsa(
        self,
        layer,
        query,
        kv_cache,
        attn_metadata,
        output,
        token_to_req,
        logical_positions,
        seq_lens,
    ):
        info = QSA_DVA_REGISTRY.get(kv_cache[0].data_ptr())
        if info is None:
            return orig_dispatch(
                self, layer, query, kv_cache, attn_metadata, output, token_to_req, logical_positions, seq_lens
            )
        num_tokens = attn_metadata.num_actual_tokens
        output.zero_()
        if num_tokens == 0:
            return output

        groups_cap = layer.indexer.token_topk // layer.indexer.compress_ratio
        packed_width = groups_cap + layer.indexer.compress_ratio - 1
        compact_indices = layer.topk_indices_buffer[:num_tokens, :packed_width]
        scratch = get_scratch_pool(query.device, info.num_kv_heads, info.head_dim, groups_cap, query.dtype)

        request_plan = getattr(attn_metadata, "qsa_request_plan", None)
        if request_plan is None:
            mode_name, _, _ = kv_mode_chunk_bytes(info.kv_mode)
            logger.info_once(
                "QSA attention is using AscendC v2 SIMD Tiered DVA backend (kv_mode=%d [%s]).",
                info.kv_mode,
                mode_name,
            )
            result = _run_dva_decode_span(
                info,
                scratch,
                query[:num_tokens],
                compact_indices,
                attn_metadata.block_table,
                token_to_req[:num_tokens],
                logical_positions[:num_tokens],
                seq_lens,
                output[:num_tokens],
                prepared_metadata=getattr(attn_metadata, "qsa_gbsa_metadata", None),
            )
            if getattr(attn_metadata, "pcp_full_graph", False):
                result.masked_fill_(logical_positions[:num_tokens, None, None] < 0, 0)
            return result

        for start, end in request_plan.decode_spans:
            _run_dva_decode_span(
                info,
                scratch,
                query[start:end],
                compact_indices[start:end],
                attn_metadata.block_table,
                token_to_req[start:end],
                logical_positions[start:end],
                seq_lens,
                output[start:end],
                prepared_metadata=None,
            )
        for batch, prepared in zip(request_plan.union_batches, request_plan.prepared_union_batches):
            s, e = batch.query_start, batch.query_end
            _run_dva_union_batch(
                info,
                scratch,
                query[s:e],
                compact_indices[s:e],
                batch,
                prepared,
                output[s:e],
            )
        return output[:num_tokens]

    qsa_mod.AscendQSAImpl.do_kv_cache_update = patched_do_kv_cache_update
    qsa_mod.AscendQSAImpl._dispatch_qsa = patched_dispatch_qsa


_QWEN4_REASONING_EFFORT_ALIASES: dict[str, str] = {
    "off": "off",
    "none": "off",
    "disabled": "off",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
}


def _normalize_qwen4_reasoning_effort(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    return _QWEN4_REASONING_EFFORT_ALIASES.get(value.strip().lower(), value)


def _install_qwen4_reasoning_effort_patch() -> None:
    import dataclasses

    renderer_modules = ("vllm_ascend.patch.platform._qwen4_frontend", "vllm.renderers.qwen4")
    parser_modules = ("vllm_ascend.patch.platform._qwen4_frontend", "vllm.parser.qwen4")

    for mod_name in renderer_modules:
        try:
            mod = __import__(mod_name, fromlist=["Qwen4Renderer"])
        except ImportError:
            continue
        renderer_cls = getattr(mod, "Qwen4Renderer", None)
        if renderer_cls is None or getattr(renderer_cls._apply_chat_template, "_qsa_dva_effort_patched", False):
            continue
        orig_apply = renderer_cls._apply_chat_template

        def _make_patched_apply(orig_fn):
            def patched_apply_chat_template(self, conversation, params):
                raw_kwargs = getattr(params, "chat_template_kwargs", None)
                if isinstance(raw_kwargs, dict) and "reasoning_effort" in raw_kwargs:
                    orig_effort = raw_kwargs.get("reasoning_effort")
                    norm_effort = _normalize_qwen4_reasoning_effort(orig_effort)
                    if norm_effort != orig_effort:
                        new_kwargs = dict(raw_kwargs)
                        new_kwargs["reasoning_effort"] = norm_effort
                        params = dataclasses.replace(params, chat_template_kwargs=new_kwargs)
                return orig_fn(self, conversation, params)

            patched_apply_chat_template._qsa_dva_effort_patched = True  # type: ignore[attr-defined]
            return patched_apply_chat_template

        renderer_cls._apply_chat_template = _make_patched_apply(orig_apply)

    for mod_name in parser_modules:
        try:
            mod = __import__(mod_name, fromlist=["Qwen4Parser"])
        except ImportError:
            continue
        parser_cls = getattr(mod, "Qwen4Parser", None)
        if parser_cls is None or getattr(parser_cls.__init__, "_qsa_dva_effort_patched", False):
            continue
        orig_init = parser_cls.__init__

        def _make_patched_init(orig_fn):
            def patched_parser_init(self, tokenizer, tools=None, **kwargs):
                raw_kwargs = kwargs.get("chat_template_kwargs")
                if isinstance(raw_kwargs, dict) and "reasoning_effort" in raw_kwargs:
                    orig_effort = raw_kwargs.get("reasoning_effort")
                    norm_effort = _normalize_qwen4_reasoning_effort(orig_effort)
                    if norm_effort != orig_effort:
                        new_kwargs = dict(raw_kwargs)
                        new_kwargs["reasoning_effort"] = norm_effort
                        kwargs = dict(kwargs)
                        kwargs["chat_template_kwargs"] = new_kwargs
                return orig_fn(self, tokenizer, tools, **kwargs)

            patched_parser_init._qsa_dva_effort_patched = True  # type: ignore[attr-defined]
            return patched_parser_init

        parser_cls.__init__ = _make_patched_init(orig_init)


def _copy_qsa_main_blocks(info: DvaLayerInfo, copies: list[Any]) -> None:
    """Copy QSA_MAIN KV blocks across L1 HBM (BF16 or compressed planar) and L2 DVA (4-tok interleaved K|V).

    Handles hybrid modes (L1=BF16, L2=compressed) transparently via on-NPU transcode kernels
    (kv_store for L1->L2, kv_gather_flat for L2->L1) while remaining safe under cyclic copies.
    """
    if not copies or info.block_size <= 0 or info.k_tok_bytes <= 0 or info.v_tok_bytes <= 0:
        return
    qsa_dva_ops = _load_qsa_dva_ops()

    l1 = info.l1_blocks
    n_grps = info.block_size // 4
    kernel_pages = info.block_size // 128
    l1_kg = 4 * (info.l1_k_tok_bytes or info.k_tok_bytes)
    l1_vg = 4 * (info.l1_v_tok_bytes or info.v_tok_bytes)
    l2_kg = 4 * info.k_tok_bytes
    l2_vg = 4 * info.v_tok_bytes
    hybrid = info.kv_mode >= 4

    hbm_k_grps = (
        info.hbm_k.view(torch.uint8).reshape(l1, n_grps, l1_kg)
        if (l1 > 0 and info.hbm_k is not None)
        else None
    )
    hbm_v_grps = (
        info.hbm_v.view(torch.uint8).reshape(l1, n_grps, l1_vg)
        if (l1 > 0 and info.hbm_v is not None)
        else None
    )
    host_slab = info.host_slab  # (eff_dva_blocks, n_grps, l2_kg + l2_vg) uint8 pinned CPU or None
    dev = info.hbm_k.device if info.hbm_k is not None else torch.device("npu")

    if hybrid:
        touches_host_slab = any(c.src_block_id >= l1 and c.dst_block_id >= l1 for c in copies)
        if touches_host_slab:
            torch.npu.current_stream().synchronize()
        # Stage sources in target format (safe under cyclic copies).
        staged_hyb: list[tuple[str, int, Any, Any]] = []
        uniq_ids = None
        for c in copies:
            src = int(c.src_block_id)
            dst = int(c.dst_block_id)
            if src < l1 and dst < l1:
                assert hbm_k_grps is not None and hbm_v_grps is not None
                staged_hyb.append(("l1_l1", dst, hbm_k_grps[src].clone(), hbm_v_grps[src].clone()))
            elif src >= l1 and dst >= l1:
                assert host_slab is not None
                staged_hyb.append(("l2_l2", dst, host_slab[src - l1].clone(), None))
            elif src < l1 and dst >= l1:
                assert info.hbm_k is not None and info.hbm_v is not None
                k_src = info.hbm_k[src * kernel_pages : (src + 1) * kernel_pages].reshape(
                    info.block_size, info.num_kv_heads, info.head_dim
                ).clone()
                v_src = info.hbm_v[src * kernel_pages : (src + 1) * kernel_pages].reshape(
                    info.block_size, info.num_kv_heads, info.head_dim
                ).clone()
                staged_hyb.append(("l1_l2", dst, k_src, v_src))
            else:
                # L2 (compressed) -> L1 (BF16) via on-NPU kv_gather_flat
                if uniq_ids is None:
                    uniq_ids = torch.arange(n_grps, dtype=torch.int32, device=dev)
                fake_bt = torch.arange(
                    src * kernel_pages, (src + 1) * kernel_pages, dtype=torch.int32, device=dev
                )
                tmp_k = torch.empty((kernel_pages, 128, info.num_kv_heads, info.head_dim), dtype=torch.bfloat16, device=dev)
                tmp_v = torch.empty((kernel_pages, 128, info.num_kv_heads, info.head_dim), dtype=torch.bfloat16, device=dev)
                qsa_dva_ops.kv_gather_flat(
                    uniq_ids, fake_bt, info.dva_base, info.max_phys_pages,
                    tmp_k, tmp_v, info.hbm_k_addr, info.hbm_v_addr, info.hbm_phys_pages, info.kv_mode,
                )
                staged_hyb.append(("l2_l1", dst, tmp_k, tmp_v))

        if any(k == "l2_l2" for k, _, _, _ in staged_hyb) and any(k == "l2_l1" for k, _, _, _ in staged_hyb):
            torch.npu.current_stream().synchronize()

        for kind, dst, a, b in staged_hyb:
            if kind == "l1_l1":
                assert hbm_k_grps is not None and hbm_v_grps is not None
                hbm_k_grps[dst].copy_(a)
                hbm_v_grps[dst].copy_(b)
            elif kind == "l2_l2":
                assert host_slab is not None
                host_slab[dst - l1].copy_(a)
            elif kind == "l1_l2":
                dst_slots = torch.arange(dst * info.block_size, (dst + 1) * info.block_size, dtype=torch.int64, device=dev)
                qsa_dva_ops.kv_store(
                    a, b, dst_slots, info.dva_base, info.max_phys_pages,
                    info.hbm_k_addr, info.hbm_v_addr, info.hbm_phys_pages, info.kv_mode,
                )
            else:
                assert info.hbm_k is not None and info.hbm_v is not None
                info.hbm_k[dst * kernel_pages : (dst + 1) * kernel_pages].copy_(a)
                info.hbm_v[dst * kernel_pages : (dst + 1) * kernel_pages].copy_(b)
        return

    touches_l2 = any(c.src_block_id >= l1 or c.dst_block_id >= l1 for c in copies)
    if touches_l2:
        torch.npu.current_stream().synchronize()

    # Non-hybrid modes (0..3): L1 and L2 share identical token compression format.
    staged: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    for c in copies:
        src = int(c.src_block_id)
        dst = int(c.dst_block_id)
        if src < l1:
            assert hbm_k_grps is not None and hbm_v_grps is not None
            staged.append((dst, hbm_k_grps[src].clone(), hbm_v_grps[src].clone()))
        else:
            assert host_slab is not None
            row = host_slab[src - l1]
            staged.append((dst, row[:, :l2_kg].clone(), row[:, l2_kg : l2_kg + l2_vg].clone()))

    for dst, sk, sv in staged:
        if dst < l1:
            assert hbm_k_grps is not None and hbm_v_grps is not None
            if sk.device != hbm_k_grps.device:
                hbm_k_grps[dst].copy_(sk.to(hbm_k_grps.device))
                hbm_v_grps[dst].copy_(sv.to(hbm_v_grps.device))
            else:
                hbm_k_grps[dst].copy_(sk)
                hbm_v_grps[dst].copy_(sv)
        else:
            assert host_slab is not None
            l2_idx = dst - l1
            if sk.device.type != "cpu":
                host_slab[l2_idx, :, :l2_kg].copy_(sk.cpu())
                host_slab[l2_idx, :, l2_kg : l2_kg + l2_vg].copy_(sv.cpu())
            else:
                host_slab[l2_idx, :, :l2_kg].copy_(sk)
                host_slab[l2_idx, :, l2_kg : l2_kg + l2_vg].copy_(sv)


def _install_cow_copy_patch() -> None:
    """Route copy-on-write block copies per independent hybrid block pool."""
    import vllm.v1.worker.gpu.model_runner as gpu_mr
    import vllm_ascend.patch.worker.patch_model_runner as patch_mr
    import vllm_ascend.worker.utils as asc_utils

    orig_copy = asc_utils.copy_kv_cache_blocks_inplace

    def patched_copy_kv_cache_blocks_inplace(kv_caches, num_blocks, kv_cache_block_copies):
        if not is_enabled() or not kv_cache_block_copies or not _POOL_NUM_BLOCKS:
            return orig_copy(kv_caches, num_blocks, kv_cache_block_copies)

        copies_by_pool: dict[str, list[Any]] = {}
        for c in kv_cache_block_copies:
            gid = getattr(c, "kv_cache_group_id", -1)
            pk = _GROUP_POOL_KIND.get(gid, "gdn") if gid >= 0 else "gdn"
            copies_by_pool.setdefault(pk, []).append(c)

        tensors_by_pool: dict[str, list[torch.Tensor]] = {}
        qsa_infos: list[DvaLayerInfo] = []
        seen_infos: set[int] = set()

        for entry in kv_caches:
            if entry is None:
                continue
            t_list = (entry,) if isinstance(entry, torch.Tensor) else entry
            for t in t_list:
                if t is None or not isinstance(t, torch.Tensor):
                    continue
                ptr = t.data_ptr()
                if ptr in QSA_DVA_REGISTRY:
                    if ptr not in seen_infos:
                        seen_infos.add(ptr)
                        qsa_infos.append(QSA_DVA_REGISTRY[ptr])
                    continue
                if ptr in _QSA_MAIN_V_PTRS:
                    continue
                meta = _TENSOR_POOL_META.get(ptr)
                if meta is not None:
                    tensors_by_pool.setdefault(meta[0], []).append(t)
                else:
                    # Extra tensors (e.g. replayssm_block_copy_tensors): match by dim 0 divisibility
                    gdn_nb = _POOL_NUM_BLOCKS.get("gdn", 0)
                    if gdn_nb > 0 and t.shape[0] % gdn_nb == 0 and t.shape[0] % num_blocks != 0:
                        tensors_by_pool.setdefault("gdn", []).append(t)
                    elif t.shape[0] % num_blocks == 0:
                        tensors_by_pool.setdefault("qsa", []).append(t)

        for pool_kind, pcopies in copies_by_pool.items():
            if pool_kind == "qsa":
                continue
            ptensors = tensors_by_pool.get(pool_kind)
            p_nb = _POOL_NUM_BLOCKS.get(pool_kind, 0)
            if pcopies and ptensors and p_nb > 0:
                orig_copy(ptensors, p_nb, pcopies)

        qsa_copies = copies_by_pool.get("qsa")
        if qsa_copies:
            qsa_tensors = tensors_by_pool.get("qsa")
            if qsa_tensors:
                orig_copy(qsa_tensors, num_blocks, qsa_copies)
            for info in qsa_infos:
                _copy_qsa_main_blocks(info, qsa_copies)

    asc_utils.copy_kv_cache_blocks_inplace = patched_copy_kv_cache_blocks_inplace
    patch_mr.copy_kv_cache_blocks_inplace = patched_copy_kv_cache_blocks_inplace
    gpu_mr.copy_kv_cache_blocks_inplace = patched_copy_kv_cache_blocks_inplace


def _install_kv_zeroer_patch() -> None:
    import vllm_ascend.models.qwen4_exp.cache_config as cc
    import vllm_ascend.worker.v2.utils as v2_utils

    orig_init = v2_utils.AscendV2KVBlockZeroer.__init__

    def patched_zeroer_init(self, *args, **kwargs):
        if is_enabled() and _DVA_ALLOC_META:
            excl = set(kwargs.get("excluded_cache_components") or ())
            for ln, meta in _DVA_ALLOC_META.items():
                if meta.get("role") in (cc.QSA_MAIN, cc.PLE) or meta.get("is_draft_swa", False):
                    excl.add((ln, 0))
                    excl.add((ln, 1))
            kwargs["excluded_cache_components"] = excl
        return orig_init(self, *args, **kwargs)

    v2_utils.AscendV2KVBlockZeroer.__init__ = patched_zeroer_init


def _install_compiler_cache_safety_patch() -> None:
    """Guard against upstream npugraph_ex cross-subgraph cache contamination."""
    import re
    import vllm_ascend.compilation.compiler_interface as ci

    orig_compile = ci.npugraph_ex_compile
    orig_load = ci.AscendCompiler.load

    def safe_npugraph_ex_compile(*args, **kwargs):
        try:
            import npugraph_ex.npu_fx_compiler as nfx
            saved = nfx._NpuFxCompiler._get_compiled_gm
        except Exception:
            nfx = None
            saved = None
        try:
            return orig_compile(*args, **kwargs)
        finally:
            if nfx is not None and saved is not None:
                nfx._NpuFxCompiler._get_compiled_gm = saved

    def safe_load(self, handle, graph, example_inputs, graph_index, compile_range):
        key, path = handle
        if path and os.path.exists(path):
            try:
                py_code = open(path).read()
                n_placeholders = sum(1 for n in graph.graph.nodes if n.op == "placeholder")
                m = re.search(r"def forward\(\*args.*?\n\s+([a-zA-Z0-9_, ]+)\s*=\s*args\b", py_code)
                if m:
                    n_expected = len([x.strip() for x in m.group(1).split(",") if x.strip()])
                    if n_expected != n_placeholders:
                        logger.warning(
                            "Detected mismatched npugraph_ex cache %s (expects %d args, graph has %d placeholders); purging.",
                            path, n_expected, n_placeholders,
                        )
                        try:
                            os.remove(path)
                        except OSError:
                            pass
            except Exception as exc:
                logger.warning("npugraph_ex cache validation warning for %s: %s", path, exc)
        return orig_load(self, handle, graph, example_inputs, graph_index, compile_range)

    ci.npugraph_ex_compile = safe_npugraph_ex_compile
    ci.AscendCompiler.load = safe_load




def _install_mm_encoder_cache_patch() -> None:
    target_cache = mm_encoder_cache_tokens()
    if target_cache <= 0:
        return
    try:
        import vllm.v1.core.encoder_cache_manager as ecm
    except ImportError:
        return
    orig_fn = getattr(ecm, "compute_mm_encoder_budget", None)
    if orig_fn is None or getattr(orig_fn, "_qsa_dva_mm_cache_patched", False):
        return

    def patched_compute_mm_encoder_budget(scheduler_config, mm_max_toks_per_item):
        compute_budget, cache_size = orig_fn(scheduler_config, mm_max_toks_per_item)
        if cache_size > 0 and target_cache > cache_size:
            cache_size = target_cache
        return compute_budget, cache_size

    patched_compute_mm_encoder_budget._qsa_dva_mm_cache_patched = True  # type: ignore[attr-defined]
    ecm.compute_mm_encoder_budget = patched_compute_mm_encoder_budget
    try:
        import vllm.multimodal.encoder_budget as eb
        eb.compute_mm_encoder_budget = patched_compute_mm_encoder_budget
    except ImportError:
        pass
    logger.info(
        "QSA Tiered v2 MM encoder cache decoupled: target encoder_cache_size=%d tokens (compute budget unchanged)",
        target_cache,
    )


def _install_input_adapter_hbm_leak_fix() -> None:
    """Prevent unbounded NPU HBM growth in Qwen4ExpPreparedInputAdapter.

    Upstream vllm_ascend caches MRoPE cos/sin tensors in ``_rope_buffers`` (keyed by
    ``num_tokens``) and LightningIndexer/GBSA metadata in ``_metadata_buffers`` (keyed
    by ``(requests, rows, tensor_storage_signatures)``) on EVERY step, including eager
    prefill/mixed steps (``full_graph=False, for_capture=False``).  Over hours of diverse
    prefill lengths (``1..max_num_batched_tokens``), both dicts accumulate gigabytes of
    orphaned NPU tensors until OOM.

    Fixed-address persistent buffers are only required for ACLGraph capture
    (``for_capture=True`` / ``prepare_dummy_inputs``) and FULL ACLGraph replay
    (``cudagraph_mode == CUDAGraphMode.FULL``), which span only the finite set of
    captured graph sizes.  Eager steps pass freshly computed tensors directly without
    retaining them in ``_rope_buffers`` or ``_metadata_buffers``.
    """
    try:
        import vllm_ascend.models.qwen4_exp.input_adapter as ia_mod
        import vllm_ascend.models.qwen4_exp.model_state as ms_mod
        from vllm.config.compilation import CUDAGraphMode
    except ImportError:
        return

    adapter_cls = ia_mod.Qwen4ExpPreparedInputAdapter
    if getattr(adapter_cls, "_qsa_dva_hbm_leak_fix_installed", False):
        return

    orig_prepare_attn = ms_mod.AscendQwen4ExpModelState.prepare_attn
    orig_prepare_dummy_inputs = ms_mod.AscendQwen4ExpModelState.prepare_dummy_inputs
    orig_persistent_metadata = adapter_cls._persistent_metadata

    def patched_state_prepare_attn(self, *args, **kwargs):
        cudagraph_mode = kwargs.get("cudagraph_mode")
        if cudagraph_mode is None and len(args) > 1:
            cudagraph_mode = args[1]
        for_capture = kwargs.get("for_capture")
        if for_capture is None and len(args) > 6:
            for_capture = args[6]
        is_graph_persistent = (cudagraph_mode == CUDAGraphMode.FULL) or bool(for_capture)
        adapter = self.qsa_prepared_input_adapter
        adapter._persist_next_positions = is_graph_persistent
        prev_meta = getattr(adapter, "_persist_active_metadata", False)
        adapter._persist_active_metadata = is_graph_persistent
        try:
            return orig_prepare_attn(self, *args, **kwargs)
        finally:
            adapter._persist_active_metadata = prev_meta

    def patched_state_prepare_dummy_inputs(self, num_reqs: int, num_tokens: int):
        # Called during ACLGraph capture (cudagraph_utils.create_forward_fn) before
        # prepare_attn; must persist fixed-address RoPE buffers for captured sizes.
        adapter = self.qsa_prepared_input_adapter
        prev_pos = getattr(adapter, "_persist_next_positions", False)
        adapter._persist_next_positions = True
        try:
            return orig_prepare_dummy_inputs(self, num_reqs, num_tokens)
        finally:
            adapter._persist_next_positions = prev_pos

    def patched_prepare_positions(self, positions: torch.Tensor, num_tokens: int) -> None:
        if positions.ndim == 1:
            positions = positions[:num_tokens]
        elif positions.ndim == 2:
            positions = positions[:, :num_tokens]
        else:
            raise ValueError("QSA positions must be one- or two-dimensional")
        persist = bool(getattr(self, "_persist_next_positions", False))
        # Consume once so any out-of-band eager call defaults to non-persistent.
        self._persist_next_positions = False
        prepared_by_cache: dict[tuple[object, ...], torch.Tensor] = {}
        for layer in self._layers:
            if layer.layer_name.startswith("mtp."):
                continue
            cache = layer.rotary_emb.cos_sin_cache
            cache_key = (
                cache.data_ptr(),
                tuple(positions.shape),
                layer.q_norm.weight.dtype,
                layer.q_norm.weight.device,
            )
            prepared = prepared_by_cache.get(cache_key)
            if prepared is not None:
                if isinstance(layer.rotary_emb, ia_mod._Qwen4ExpPreparedRotaryEmbedding):
                    layer.rotary_emb.set_prepared_cos_sin(prepared)
                else:
                    layer._qsa_prepared_cos_sin = prepared
                continue
            safe_positions = positions.clamp(0, cache.shape[0] - 1).contiguous()
            gathered = cache[safe_positions]
            target_dtype = layer.q_norm.weight.dtype
            if gathered.device != layer.q_norm.weight.device:
                gathered = gathered.to(layer.q_norm.weight.device)
            if gathered.dtype != target_dtype:
                gathered = gathered.to(target_dtype)
            if persist:
                key = (cache.data_ptr(), tuple(gathered.shape), gathered.dtype, gathered.device)
                buffer = self._rope_buffers.get(key)
                if buffer is None:
                    buffer = torch.empty_like(gathered)
                    self._rope_buffers[key] = buffer
                buffer.copy_(gathered)
                out_tensor = buffer
            else:
                out_tensor = gathered
            if isinstance(layer.rotary_emb, ia_mod._Qwen4ExpPreparedRotaryEmbedding):
                layer.rotary_emb.set_prepared_cos_sin(out_tensor)
            else:
                layer._qsa_prepared_cos_sin = out_tensor
            prepared_by_cache[cache_key] = out_tensor
        step = int(getattr(self, "_qsa_dva_diag_steps", 0)) + 1
        self._qsa_dva_diag_steps = step
        if step == 500 or step % 5000 == 0:
            try:
                alloc_gb = torch.npu.memory_allocated() / (1024 ** 3)
                resv_gb = torch.npu.memory_reserved() / (1024 ** 3)
                logger.info(
                    "[QSA-DVA] input_adapter stats (step=%d): rope_bufs=%d meta_bufs=%d "
                    "npu_alloc=%.2fGiB npu_resv=%.2fGiB",
                    step, len(self._rope_buffers), len(self._metadata_buffers), alloc_gb, resv_gb,
                )
            except Exception:
                pass

    def patched_persistent_metadata(self, signature, generated: torch.Tensor) -> torch.Tensor:
        if not getattr(self, "_persist_active_metadata", False):
            return generated
        return orig_persistent_metadata(self, signature, generated)

    ms_mod.AscendQwen4ExpModelState.prepare_attn = patched_state_prepare_attn
    ms_mod.AscendQwen4ExpModelState.prepare_dummy_inputs = patched_state_prepare_dummy_inputs
    adapter_cls.prepare_positions = patched_prepare_positions
    adapter_cls._persistent_metadata = patched_persistent_metadata
    adapter_cls._qsa_dva_hbm_leak_fix_installed = True
    logger.info(
        "Installed Qwen4ExpPreparedInputAdapter HBM leak fix "
        "(persistent _rope_buffers/_metadata_buffers restricted to ACLGraph capture/FULL replay)"
    )


def install_platform() -> None:
    global _INSTALLED_PLATFORM
    if _INSTALLED_PLATFORM or not is_enabled():
        return
    _INSTALLED_PLATFORM = True
    _install_cache_config_patch()
    _install_coordinator_patch()
    _install_qwen4_reasoning_effort_patch()
    _install_mm_encoder_cache_patch()
    mode_name, _, _ = kv_mode_chunk_bytes()
    logger.info(
        "Installed Qwen4 QSA Tiered DVA v2 platform patches (mode=%s, GB=%.1f, L1=%d, GDN=%d, DraftSWA=%d)",
        mode_name, dva_pool_gb(), hbm_l1_blocks(), gdn_hbm_blocks(), draft_hbm_blocks(),
    )


def install_worker() -> None:
    global _INSTALLED_WORKER
    if _INSTALLED_WORKER or not is_enabled():
        return
    _INSTALLED_WORKER = True
    install_platform()
    _install_attn_utils_patch()
    _install_qsa_impl_patch()
    _install_kv_zeroer_patch()
    _install_cow_copy_patch()
    _install_compiler_cache_safety_patch()
    _install_input_adapter_hbm_leak_fix()
    logger.info("Installed Qwen4 QSA Tiered DVA v2 worker patches (AscendC SIMD compressed kernels active!)")

"""Qwen4 QSA Tiered L1-HBM + L2-Host-DRAM DVA Sparse KV Offload plugin for vLLM-Ascend.

Inspired by MiniMax-AI/MFlashKV (https://github.com/MiniMax-AI/MFlashKV), adapted for
Huawei Atlas 800I/T A2 (Ascend 910B1 / 910B2 / 910B2C / 910B3 / 910B4 / 910B4-1) and A3.

Activated strictly when env var QWEN4_QSA_DVA_OFFLOAD=1 (complete no-op when 0/unset).
Keeps QSA_COMPRESSED/QSA_RAW indexers, a bounded GDN/PLE pool, and an L1 hot KV tier
in NPU HBM while spilling cold QSA_MAIN BF16 K/V blocks into MemFabric Host-DRAM mapped
directly into the NPU AIV address space (DVA).

Custom AscendC AIV kernels (qsa_dva_ops) execute direct hybrid L1-HBM / L2-Host-DVA
store and top-k sparse gather inside FULL_DECODE_ONLY ACLGraph with zero CPU sync,
zero-copy L1 HBM prefill fast path, and 100% bit-exact BF16 fidelity.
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
from vllm.utils.math_utils import cdiv, round_up

_PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
if _PLUGIN_DIR not in sys.path:
    sys.path.insert(0, _PLUGIN_DIR)

_INSTALLED_PLATFORM = False
_INSTALLED_WORKER = False

# Strong references to prevent GC of MemFabric Host DRAM slabs.
_HOST_SLAB_REFS: list[Any] = []
_OFFLOAD_INITIALIZED = False


@dataclass(frozen=True)
class DvaLayerInfo:
    dva_base: int
    max_phys_pages: int
    num_kv_heads: int
    head_dim: int
    hbm_k: torch.Tensor | None = None
    hbm_v: torch.Tensor | None = None
    hbm_k_addr: int = 0
    hbm_v_addr: int = 0
    hbm_phys_pages: int = 0


# Keyed by dummy_k.data_ptr() -> DvaLayerInfo
QSA_DVA_REGISTRY: dict[int, DvaLayerInfo] = {}

# Per-layer allocation metadata handed from _allocate_kv_cache -> _reshape_kv_cache_v2
_DVA_ALLOC_META: dict[str, dict[str, Any]] = {}


def is_enabled() -> bool:
    return os.environ.get("QWEN4_QSA_DVA_OFFLOAD", "0") == "1"


def dva_pool_gb() -> float:
    return float(os.environ.get("QWEN4_QSA_DVA_GB", "32"))


def gdn_hbm_blocks() -> int:
    return int(os.environ.get("QWEN4_QSA_DVA_GDN_BLOCKS", "192"))


def hbm_l1_blocks() -> int:
    raw = os.environ.get("QWEN4_QSA_DVA_HBM_BLOCKS", "0").strip().lower()
    if not raw or raw == "auto":
        return 0
    return max(0, int(raw))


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
            logger.info_once("Loading QSA DVA AscendC kernel (%s): %s", soc, matches[0])
            _QSA_DVA_OPS_MOD = _load_so_module(matches[0])
            return _QSA_DVA_OPS_MOD

    # Auto-compile on-demand for unlisted SoCs (e.g., Ascend 910_93 A3 or x86_64 hosts)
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
        raise RuntimeError(f"Auto-compilation of qsa_dva_ops for SoC '{soc}' produced no .so in {cache_dir}")
    _QSA_DVA_OPS_MOD = _load_so_module(matches[0])
    return _QSA_DVA_OPS_MOD


def max_scratch_rows() -> int:
    return int(os.environ.get("QWEN4_QSA_DVA_SCRATCH_ROWS", "64"))


def scratch_pages_per_row() -> int:
    return 17  # 17 * 128 = 2176 tokens >= 2048 + 3 residual


class QSADvaScratchPool:
    """Shared fixed-address NPU scratch buffer reused across all QSA layers."""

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
            "Allocated shared QSA DVA NPU scratch pool: %d rows x %d pages (%.1f MiB total)",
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

    # Track Pass-1 budget planning vs Pass-2 exact-block unification in get_kv_cache_configs.
    # Upstream vLLM Pass-2 calls builder.get_kv_cache_config_from_groups(..., min_num_blocks),
    # which Ascend forwards as available_memory = min_num_blocks * pool_bytes. For affine-overhead
    # tiered KV pools (fixed GDN/L1/scratch + linear r4+r5), Pass-2 must materialize exact
    # min_num_blocks instead of subtracting fixed_hbm a second time.
    _plan_tls = threading.local()

    def patched_pool_bytes(kv_cache_groups):
        if not is_enabled():
            return orig_pool_bytes(kv_cache_groups)
        layout1 = cc.build_qwen4_kv_cache_layout(kv_cache_groups, num_blocks=1)
        if layout1 is None:
            return None
        r4_p = layout1.region("r4").page_size_bytes
        r5_p = layout1.region("r5").page_size_bytes
        hidden_p = sum(cc._private_page_bytes(o) for o in layout1.owners if o.role == cc.HIDDEN)
        return layout1.slot_count * (r4_p + r5_p) + hidden_p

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
        private_owners = [o for o in layout1.owners if o.role in (cc.HIDDEN, cc.PLE)]
        scratch_reserve = int(os.environ.get("QWEN4_QSA_DVA_SCRATCH_MB", "384")) * 1024 * 1024
        dva_per_block = max(1, num_qsa_layers * r0_p)
        req_l1_blocks = hbm_l1_blocks()

        eff_gdn_blocks = min(gdn_blocks, num_blocks)
        eff_l1_blocks = min(req_l1_blocks, num_blocks)
        eff_dva_blocks = max(0, num_blocks - eff_l1_blocks)

        if log_summary:
            qsa_block_size = 1152
            for o in layout1.owners:
                if o.role == cc.QSA_MAIN:
                    qsa_block_size = getattr(o.spec, "block_size", 1152)
                    break
            dva_gib = (eff_dva_blocks * dva_per_block) / (1024 ** 3)
            l1_gib = (eff_l1_blocks * dva_per_block) / (1024 ** 3)
            r45_gib = (num_blocks * layout1.slot_count * (r4_p + r5_p)) / (1024 ** 3)
            gdn_gib = (eff_gdn_blocks * gdn_slot_count * r0_p) / (1024 ** 3)
            logger.info_once(
                "Qwen4 QSA Tiered KV pool: %d blocks (~%.2fM tokens) = L1 HBM[%d] (%.2f GiB/card, ~%.0fK tok) + "
                "L2 Host DVA[%d] (%.2f GiB/card), total HBM=%.2f GiB/card (L1=%.2f + r4+r5=%.2f + GDN[%d]=%.2f + scratch=%d MiB)",
                num_blocks,
                (num_blocks * qsa_block_size) / 1e6,
                eff_l1_blocks,
                l1_gib,
                (eff_l1_blocks * qsa_block_size) / 1e3,
                eff_dva_blocks,
                dva_gib,
                l1_gib + r45_gib + gdn_gib,
                l1_gib,
                r45_gib,
                eff_gdn_blocks,
                gdn_gib,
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
        tensors.extend(
            cc.KVCacheTensor(
                size=cc._private_page_bytes(o) * (eff_gdn_blocks if o.role == cc.PLE else num_blocks),
                layers=[o.layer_name],
                layer_stride=cc._private_page_bytes(o) * (eff_gdn_blocks if o.role == cc.PLE else num_blocks),
                block_stride=cc._private_page_bytes(o),
                offset=0,
            )
            for o in private_owners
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
        hidden_per_block = sum(cc._private_page_bytes(o) for o in private_owners if o.role == cc.HIDDEN)
        hbm_per_block = max(1, layout1.slot_count * (r4_p + r5_p) + hidden_per_block)
        inferred_blocks = max(1, available_memory // hbm_per_block)

        # Probe calls (num_blocks == 1) materialize exact 1 block without logging.
        if inferred_blocks == 1 and available_memory <= hbm_per_block:
            return _build_tiered_kv_cache_config(
                vllm_config, kv_cache_groups, layout1, 1, log_summary=False
            )

        # Pass-2 cross-rank unification shrink: materialize exact min_num_blocks directly.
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
        ple_per_block = sum(cc._private_page_bytes(o) for o in private_owners if o.role == cc.PLE)

        scratch_reserve = int(os.environ.get("QWEN4_QSA_DVA_SCRATCH_MB", "384")) * 1024 * 1024
        dva_per_block = max(1, num_qsa_layers * r0_p)
        req_l1_blocks = hbm_l1_blocks()
        l1_hbm_bytes = req_l1_blocks * dva_per_block

        fixed_hbm = gdn_slot_count * gdn_blocks * r0_p + ple_per_block * gdn_blocks + scratch_reserve + l1_hbm_bytes
        avail_for_qsa = max(hbm_per_block, available_memory - fixed_hbm)
        hbm_max_blocks = max(1, avail_for_qsa // hbm_per_block)

        dva_bytes_budget = max(0, int(dva_pool_gb() * (1024 ** 3)) - 128 * 1024 * 1024)
        dva_max_blocks = max(0, dva_bytes_budget // dva_per_block)
        target_blocks = max(1, req_l1_blocks + dva_max_blocks)

        if hbm_max_blocks < target_blocks:
            logger.warning(
                "Qwen4 QSA Tiered KV: available HBM %.2f GiB constrained pool to %d blocks (< target %d = L1[%d] + L2[%d]). "
                "Consider setting --kv-cache-memory-bytes or reducing QWEN4_QSA_DVA_HBM_BLOCKS.",
                available_memory / (1024 ** 3),
                hbm_max_blocks,
                target_blocks,
                req_l1_blocks,
                dva_max_blocks,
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
    from vllm.v1.core.single_type_kv_cache_manager import CrossAttentionManager, MambaManager
    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

    orig_factory = pcoord.get_kv_cache_coordinator

    def _split_gdn_pool_on_coordinator(coord: Any) -> Any:
        has_mamba = any(isinstance(m, MambaManager) for m in coord.single_type_managers)
        has_full = any(
            isinstance(pcoord._manager_spec(g.kv_cache_spec), FullAttentionSpec)
            for g in coord.kv_cache_config.kv_cache_groups
        )
        if not (has_mamba and has_full):
            return coord

        gdn_blocks = min(gdn_hbm_blocks(), coord.block_pool.num_gpu_blocks)
        bp = coord.block_pool
        gdn_pool = BlockPool(
            num_gpu_blocks=gdn_blocks,
            enable_caching=bp.enable_caching,
            hash_block_size=bp.hash_block_size,
            enable_kv_cache_events=False,
            metrics_collector=None,
            num_hash_lookahead_tokens=getattr(bp, "num_hash_lookahead_tokens", 0),
        )
        coord.gdn_block_pool = gdn_pool
        mamba_gids: set[int] = set()
        for gid, mgr in enumerate(coord.single_type_managers):
            if isinstance(mgr, MambaManager):
                mgr.block_pool = gdn_pool
                mgr.null_block = gdn_pool.null_block
                mamba_gids.add(gid)

        # Route deferred_frees / CoW free_blocks calls on coord.block_pool back to their owning pool!
        gdn_block_obj_ids = {id(b) for b in gdn_pool.blocks}
        orig_bp_free_blocks = bp.free_blocks

        def _routed_free_blocks(ordered_blocks):
            qsa_blks = []
            gdn_blks = []
            for blk in ordered_blocks:
                if id(blk) in gdn_block_obj_ids:
                    gdn_blks.append(blk)
                else:
                    qsa_blks.append(blk)
            if qsa_blks:
                orig_bp_free_blocks(qsa_blks)
            if gdn_blks:
                gdn_pool.free_blocks(gdn_blks)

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
            "QSA Tiered coordinator split: QSA block_pool=%d blocks (L1 HBM=%d, L2 DVA=%d), GDN/PLE HBM block_pool=%d blocks (groups=%s)",
            bp.num_gpu_blocks,
            eff_l1,
            bp.num_gpu_blocks - eff_l1,
            gdn_blocks,
            tuple(sorted(mamba_gids)),
        )

        # Wrap get_num_blocks_to_allocate so GDN/PLE allocations check gdn_block_pool!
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
                if i in mamba_gids:
                    gdn_needed += need
                else:
                    qsa_needed += need
            if gdn_needed > gdn_pool.get_num_free_blocks():
                # Signal insufficient GDN HBM blocks so KVCacheManager cleanly waits/preempts
                return bp.num_gpu_blocks + 1
            return qsa_needed

        coord.get_num_blocks_to_allocate = _wrapped_get_num_blocks_to_allocate

        # Fix find_longest_cache_hit / find_longest_cache_hit_per_group so MambaSpec looks up gdn_pool!
        if hasattr(coord, "attention_groups") and bp.enable_caching:
            orig_flch = coord.find_longest_cache_hit

            def _wrapped_find_longest_cache_hit(block_hashes, max_cache_hit_length):
                # Patch manager_cls.find_longest_cache_hit dispatch for MambaSpec -> gdn_pool
                orig_mamba_fn = MambaManager.find_longest_cache_hit

                @classmethod  # type: ignore[misc]
                def _mamba_flch_redirect(cls, *args, **kwargs):
                    if kwargs.get("block_pool") is bp:
                        kwargs["block_pool"] = gdn_pool
                    return orig_mamba_fn.__func__(cls, *args, **kwargs)

                MambaManager.find_longest_cache_hit = _mamba_flch_redirect  # type: ignore[assignment]
                try:
                    return orig_flch(block_hashes, max_cache_hit_length)
                finally:
                    MambaManager.find_longest_cache_hit = orig_mamba_fn  # type: ignore[assignment]

            coord.find_longest_cache_hit = _wrapped_find_longest_cache_hit

            if hasattr(coord, "find_longest_cache_hit_per_group"):
                orig_flch_pg = coord.find_longest_cache_hit_per_group

                def _wrapped_flch_pg(block_hashes, max_cache_hit_length):
                    orig_mamba_fn = MambaManager.find_longest_cache_hit

                    @classmethod  # type: ignore[misc]
                    def _mamba_flch_redirect(cls, *args, **kwargs):
                        if kwargs.get("block_pool") is bp:
                            kwargs["block_pool"] = gdn_pool
                        return orig_mamba_fn.__func__(cls, *args, **kwargs)

                    MambaManager.find_longest_cache_hit = _mamba_flch_redirect  # type: ignore[assignment]
                    try:
                        return orig_flch_pg(block_hashes, max_cache_hit_length)
                    finally:
                        MambaManager.find_longest_cache_hit = orig_mamba_fn  # type: ignore[assignment]

                coord.find_longest_cache_hit_per_group = _wrapped_flch_pg

        return coord

    def patched_get_kv_cache_coordinator(*args, **kwargs):
        coord = orig_factory(*args, **kwargs)
        if is_enabled():
            return _split_gdn_pool_on_coordinator(coord)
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
        eff_l1_blocks = min(hbm_l1_blocks(), num_blocks)
        eff_dva_blocks = max(0, num_blocks - eff_l1_blocks)
        alignment = 2 * 1024 * 1024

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
        layer_dva_bytes = eff_dva_blocks * r0.page_size_bytes
        total_dva_bytes = num_qsa_layers * layer_dva_bytes

        # 1. Initialize L2 Host DRAM DVA slab (only for eff_dva_blocks!)
        dev_idx = torch_npu.npu.current_device()
        host_dva_base = 0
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
                    host_slab[off : off + r0.page_size_bytes].zero_()

        # 2. Allocate L1 HBM backing for QSA_MAIN hot tier (separate contiguous K & V per layer!)
        l1_layer_bytes = eff_l1_blocks * r0.page_size_bytes
        l1_layer_stride = round_up(l1_layer_bytes, qwen4_layout.alignment) if eff_l1_blocks > 0 else 0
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

        # 4. Compact HBM allocation for GDN (r1 + r2) bounded to eff_gdn_blocks!
        gdn_group_counts = Counter(o.group_id for o in qwen4_layout.owners if o.role == cc.GDN)
        gdn_slot_count = max(gdn_group_counts.values(), default=0)
        gdn_slot_stride = round_up(eff_gdn_blocks * r0.page_size_bytes, qwen4_layout.alignment)
        gdn_backing = au._allocate_int8_cache_tensor(
            gdn_slot_count * gdn_slot_stride, alignment, device
        )

        logger.info_once(
            "Allocated QSA Tiered KV on device %d: L1 HBM[%d]=%.2f GiB, L2 Host DVA[%d]=%.2f GiB (base=%s, %d layers), "
            "HBM r4+r5=%.2f GiB, HBM GDN[%d]=%.2f GiB",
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
        )

        kv_cache_raw_tensors: dict[str, torch.Tensor] = {}
        qsa_slot_by_name = {o.layer_name: idx for idx, o in enumerate(qsa_main_owners)}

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
                    "dva_base": (host_dva_base + layer_idx * layer_dva_bytes) if total_dva_bytes > 0 else 0,
                    "num_blocks": num_blocks,
                    "l1_blocks": eff_l1_blocks,
                    "l1_offset": layer_idx * l1_layer_stride,
                    "l1_bytes": l1_layer_bytes,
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
                    "r1_off": r1.offset,
                    "r2_off": r2.offset,
                    "block_stride": r0.page_size_bytes,
                    "num_blocks": eff_gdn_blocks,
                }
            elif owner.role == cc.PLE:
                size = owner.spec.state_content_size_bytes
                kv_cache_raw_tensors[ln] = au._allocate_int8_cache_tensor(
                    eff_gdn_blocks * size, alignment, device
                )
                _DVA_ALLOC_META[ln] = {
                    "role": cc.PLE,
                    "num_blocks": eff_gdn_blocks,
                }
            elif owner.role == cc.HIDDEN:
                size = owner.spec.page_size_bytes
                kv_cache_raw_tensors[ln] = au._allocate_int8_cache_tensor(
                    num_blocks * size, alignment, device
                )
                _DVA_ALLOC_META[ln] = {
                    "role": cc.HIDDEN,
                    "num_blocks": num_blocks,
                }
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
                    raise RuntimeError(f"Missing QSA DVA allocation metadata for layer {layer_name}")
                raw_slab = kv_cache_raw_tensors[layer_name]
                role = meta["role"]

                if role == cc.QSA_MAIN:
                    assert isinstance(kv_cache_spec, FullAttentionSpec)
                    kernel_pages = kv_cache_spec.block_size // kernel_block_size
                    max_phys_pages = meta["num_blocks"] * kernel_pages
                    l1_blocks = int(meta.get("l1_blocks", 0))
                    hbm_phys_pages = l1_blocks * kernel_pages
                    if hbm_phys_pages > 0:
                        l1_off = int(meta["l1_offset"])
                        l1_bytes = int(meta["l1_bytes"])
                        half_bytes = l1_bytes // 2
                        hbm_k = (
                            raw_slab[l1_off : l1_off + half_bytes]
                            .view(kv_cache_spec.dtype)
                            .view(hbm_phys_pages, kernel_block_size, kv_cache_spec.num_kv_heads, kv_cache_spec.head_size)
                        )
                        hbm_v = (
                            raw_slab[l1_off + half_bytes : l1_off + l1_bytes]
                            .view(kv_cache_spec.dtype)
                            .view(hbm_phys_pages, kernel_block_size, kv_cache_spec.num_kv_heads, kv_cache_spec.head_size_v)
                        )
                        hbm_k[:kernel_pages].zero_()
                        hbm_v[:kernel_pages].zero_()
                        QSA_DVA_REGISTRY[hbm_k.data_ptr()] = DvaLayerInfo(
                            dva_base=meta["dva_base"],
                            max_phys_pages=max_phys_pages,
                            num_kv_heads=kv_cache_spec.num_kv_heads,
                            head_dim=kv_cache_spec.head_size,
                            hbm_k=hbm_k,
                            hbm_v=hbm_v,
                            hbm_k_addr=hbm_k.data_ptr(),
                            hbm_v_addr=hbm_v.data_ptr(),
                            hbm_phys_pages=hbm_phys_pages,
                        )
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
                        )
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
                            (meta["r1_off"], meta["r2_off"]),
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
                    dtype_size = get_dtype_size(kv_cache_spec.dtype)
                    kv_caches[layer_name] = raw_slab.view(kv_cache_spec.dtype).view(
                        meta["num_blocks"], kv_cache_spec.block_size, -1
                    )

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
        if rows == 0 or rows > max_scratch_rows():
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
            "gbsa_dva",
            int(layer.num_heads),
            num_kv_heads,
            int(layer.head_dim),
            max_groups,
            requests,
            rows,
            sppr,
            ia_mod._tensor_storage_signature(raw.token_to_req[:rows]),
            ia_mod._tensor_storage_signature(positions),
            ia_mod._tensor_storage_signature(raw.seq_lens),
        )
        prepared = prepared_this_step.get(signature)
        if prepared is not None:
            main.qsa_gbsa_metadata = prepared
            return
        sparse_count = counts.unsqueeze(0).expand(num_kv_heads, -1).contiguous()
        sparse_idx = torch.zeros((num_kv_heads, rows, max_groups), dtype=torch.int32, device=positions.device)
        cu_q = torch.arange(rows + 1, dtype=torch.int64, device=positions.device)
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
            seqused_kv=sc_visible,
            layout_q="TND",
            layout_kv="PA_BBND",
            layout_sparse_pattern=4,
            mask_mode=1,
            quant_mode=0,
            softmax_precision=0,
            residual_block_mode=1,
            is_consistent_topk=False,
        )
        main.qsa_gbsa_metadata = self._persistent_metadata(signature, generated)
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
        # Fast single-launch in-graph path (zero Triton prep, zero per-layer metadata!)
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
        # Eager fallback chunk loop for oversized non-graph batches (e.g. warmup)
        for s in range(0, T, scratch.max_rows):
            e = min(s + scratch.max_rows, T)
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
                prepared_metadata=None,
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
        # ZERO-COPY L1 HBM FAST PATH: if ALL active pages in this packed prefill batch live in L1 HBM,
        # run stock _run_union_gbsa directly on (info.hbm_k, info.hbm_v) — 100% Pure HBM speed!
        if info.hbm_phys_pages > 0 and info.hbm_k is not None and info.hbm_v is not None:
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

        # Per-request dispatch: L1-only requests still take zero-copy HBM; spilled requests use flat hybrid gather!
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

            if info.hbm_phys_pages > 0 and info.hbm_k is not None and info.hbm_v is not None:
                req_sl_val = int(prepared.seq_lens[req_local_idx].item())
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

            def _run_range(g0: int, g1: int) -> None:
                sub_u_idx = req_u_idx[:, g0:g1, :]
                valid_mask = sub_u_idx >= 0
                valid_vals = sub_u_idx[valid_mask]
                if valid_vals.numel() == 0:
                    return
                uniq_ids, inv = torch.unique(valid_vals, sorted=True, return_inverse=True)
                n_uniq = int(uniq_ids.numel())
                if n_uniq == 0:
                    return
                if n_uniq > scratch.total_4tok_groups and (g1 - g0) > 1:
                    mid = (g0 + g1) // 2
                    _run_range(g0, mid)
                    _run_range(mid, g1)
                    return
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
                )
                out_u_idx = torch.full_like(sub_u_idx, -1)
                out_u_idx[valid_mask] = inv.to(torch.int32)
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

            _run_range(0, n_g_req)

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
            logger.info_once("QSA attention is using AscendC Host-DRAM DVA direct gather + CANN GBSA backend.")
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

        # Mixed / Prefill batch: decode spans + chunk-deduplicated flat Union-8 prefill!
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
    """Normalize standard cross-API ReasoningEffort values to Qwen4 native 4-tier scale.

    vLLM exposes 7 standard effort levels (none/minimal/low/medium/high/xhigh/max) across
    OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages, while Qwen4 native
    Qwen4ChatEncoder accepts only (off/low/high/xhigh). Patch both Qwen4Renderer and
    Qwen4Parser so top-level fields and chat_template_kwargs stay consistent across all APIs.
    """
    import dataclasses

    renderer_modules = (
        "vllm_ascend.patch.platform._qwen4_frontend",
        "vllm.renderers.qwen4",
    )
    parser_modules = (
        "vllm_ascend.patch.platform._qwen4_frontend",
        "vllm.parser.qwen4",
    )

    patched_renderers = 0
    for mod_name in renderer_modules:
        try:
            mod = __import__(mod_name, fromlist=["Qwen4Renderer"])
        except ImportError:
            continue
        renderer_cls = getattr(mod, "Qwen4Renderer", None)
        if renderer_cls is None or getattr(
            renderer_cls._apply_chat_template, "_qsa_dva_effort_patched", False
        ):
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
                        params = dataclasses.replace(
                            params, chat_template_kwargs=new_kwargs
                        )
                return orig_fn(self, conversation, params)

            patched_apply_chat_template._qsa_dva_effort_patched = True  # type: ignore[attr-defined]
            return patched_apply_chat_template

        renderer_cls._apply_chat_template = _make_patched_apply(orig_apply)
        patched_renderers += 1

    patched_parsers = 0
    for mod_name in parser_modules:
        try:
            mod = __import__(mod_name, fromlist=["Qwen4Parser"])
        except ImportError:
            continue
        parser_cls = getattr(mod, "Qwen4Parser", None)
        if parser_cls is None or getattr(
            parser_cls.__init__, "_qsa_dva_effort_patched", False
        ):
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
        patched_parsers += 1

    if patched_renderers or patched_parsers:
        logger.info_once(
            "Installed Qwen4 reasoning_effort normalization patch (renderers=%d, parsers=%d)",
            patched_renderers,
            patched_parsers,
        )


def install_platform() -> None:
    global _INSTALLED_PLATFORM
    if _INSTALLED_PLATFORM or not is_enabled():
        return
    _INSTALLED_PLATFORM = True
    _install_cache_config_patch()
    _install_coordinator_patch()
    _install_qwen4_reasoning_effort_patch()
    logger.info("Installed Qwen4 QSA Host-DRAM DVA platform patches (GB=%.1f, GDN_BLOCKS=%d)", dva_pool_gb(), gdn_hbm_blocks())



def _install_kv_zeroer_patch() -> None:
    import vllm_ascend.models.qwen4_exp.cache_config as cc
    import vllm_ascend.worker.v2.utils as v2_utils

    orig_init = v2_utils.AscendV2KVBlockZeroer.__init__

    def patched_zeroer_init(self, *args, **kwargs):
        if is_enabled() and _DVA_ALLOC_META:
            excl = set(kwargs.get("excluded_cache_components") or ())
            for ln, meta in _DVA_ALLOC_META.items():
                if meta.get("role") == cc.QSA_MAIN:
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
                            "Detected mismatched npugraph_ex cache %s (expects %d args, graph has %d placeholders); purging and recompiling.",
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

def install_worker() -> None:
    global _INSTALLED_WORKER
    if _INSTALLED_WORKER or not is_enabled():
        return
    _INSTALLED_WORKER = True
    install_platform()
    _install_attn_utils_patch()
    _install_input_adapter_patch()
    _install_qsa_impl_patch()
    _install_kv_zeroer_patch()
    _install_compiler_cache_safety_patch()
    logger.info("Installed Qwen4 QSA Tiered L1-HBM + L2-Host-DVA worker patches (AscendC kernels active!)")

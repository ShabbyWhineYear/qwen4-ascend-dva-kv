#!/usr/bin/env python3
"""Idempotently wire qsa_dva_plugin hooks into vllm-ascend and install the
SoC-agnostic MemFabric shim if the stock libmf_hybm_accoffload.so is empty.

All runtime behavior remains strictly opt-in via QWEN4_QSA_DVA_OFFLOAD=1.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def find_vllm_ascend_root() -> Path:
    spec = importlib.util.find_spec("vllm_ascend")
    if spec and spec.origin:
        return Path(spec.origin).resolve().parent
    fallback = Path("/vllm-workspace/vllm-ascend/vllm_ascend")
    if fallback.is_dir():
        return fallback
    raise RuntimeError("Cannot locate vllm_ascend installation directory")


def wire_vllm_ascend_hooks() -> None:
    va_root = find_vllm_ascend_root()
    targets = [
        (va_root / "patch" / "platform" / "__init__.py", "install_platform"),
        (va_root / "patch" / "worker" / "__init__.py", "install_worker"),
    ]
    for path, fn in targets:
        if not path.is_file():
            raise RuntimeError(f"Expected vllm-ascend hook file missing: {path}")
        txt = path.read_text(encoding="utf-8")
        marker = f"qsa_dva_plugin.{fn}()"
        if marker in txt:
            print(f"[install_hooks] Hook already present in {path}")
            continue
        snippet = (
            "\n# Opt-in Qwen4 QSA Tiered L1-HBM + L2-Host-DVA plugin (active only when QWEN4_QSA_DVA_OFFLOAD=1)\n"
            "import os as _qsa_dva_os, sys as _qsa_dva_sys\n"
            f"if _qsa_dva_os.environ.get('QWEN4_QSA_DVA_OFFLOAD', '0') == '1':\n"
            f"    if {str(ROOT_DIR)!r} not in _qsa_dva_sys.path:\n"
            f"        _qsa_dva_sys.path.insert(0, {str(ROOT_DIR)!r})\n"
            f"    import qsa_dva_plugin\n"
            f"    qsa_dva_plugin.{fn}()\n"
        )
        path.write_text(txt + snippet, encoding="utf-8")
        print(f"[install_hooks] Wired {marker} into {path}")


def install_memfabric_shim_if_needed() -> None:
    shim_src = ROOT_DIR / "prebuilt" / "libmf_hybm_accoffload_shim.so"
    if not shim_src.is_file():
        print(f"[install_hooks] Note: {shim_src} not found yet (run build_kernels.sh first).")
        return
    spec = importlib.util.find_spec("memfabric_hybrid")
    if not spec or not spec.origin:
        print("[install_hooks] Note: memfabric_hybrid package not installed; skipping shim.")
        return
    mf_lib = Path(spec.origin).resolve().parent / "lib" / "libmf_hybm_accoffload.so"
    if mf_lib.is_file() and mf_lib.stat().st_size > 0:
        print(f"[install_hooks] Keeping existing non-empty {mf_lib} ({mf_lib.stat().st_size} bytes)")
        return
    mf_lib.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(shim_src, mf_lib)
    print(f"[install_hooks] Installed SoC-agnostic MemFabric shim -> {mf_lib} ({mf_lib.stat().st_size} bytes)")


def apply_framework_patches() -> None:
    patch_script = ROOT_DIR / "scripts" / "apply_qwen4_opt_patches.py"
    if not patch_script.is_file():
        return
    if os.environ.get("QWEN4_QSA_SKIP_FRAMEWORK_PATCHES", "0") == "1":
        print("[install_hooks] Skipping framework patches (QWEN4_QSA_SKIP_FRAMEWORK_PATCHES=1)")
        return
    spec = importlib.util.spec_from_file_location("_qwen4_opt_patches", str(patch_script))
    if spec is None or spec.loader is None:
        return
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()


def main() -> None:
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    apply_framework_patches()
    wire_vllm_ascend_hooks()
    install_memfabric_shim_if_needed()
    print("[install_hooks] Done!")


if __name__ == "__main__":
    main()

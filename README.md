# Qwen4-Ascend-DVA-KV (v3)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Platform: Atlas 800I/T A2](https://img.shields.io/badge/Platform-Atlas%20800I%2FT%20A2%20(910B1--B4)-red.svg)]()
[![KV Engine: BF16 / Hybrid WHT-4bit](https://img.shields.io/badge/KV%20Engine-BF16%20%2F%20Hybrid%20WHT--4bit%20(3.20x)-brightgreen.svg)]()
[![GDN RecoverSSM: Cube-WY + 1024-tok ACLGraph](https://img.shields.io/badge/GDN%20RecoverSSM-Cube--WY%202.37x%20%2B%201024--tok%20ACLGraph-orange.svg)]()

> ⚠️ **【2026-12-18 重要稳定性更新 · 已修复 2×32GB 多模态高分辨图片 OOM（含次生 `Encoder cache miss`）与 `extreme` 768-token 边界异常】**
>
> **如果你此前在 `2×32GB`（910B4）上发送高分辨率图片 / 高并发图文请求时遇到 `torch.OutOfMemoryError: NPU out of memory`（位于 `qwen3_vl.py` / `_run_vit_fia`）或次生报错 `RuntimeError: Encoder cache miss`，现已发布免重拉镜像的直接修复：**
> - **多模态 OOM 修复**：`scripts/serve_qwen4_dva.sh` 与 `scripts/start_docker.sh` 现默认注入 **`MM_MAX_PIXELS=2097152`**（`--mm-processor-kwargs '{"size":{"longest_edge":2097152,"shortest_edge":65536}}'`，单图上限 `~1448×1448` / `2,048` 视觉 token，Encoder cache 预算减半至 `8,192`；需原图极限分辨率可设 `MM_MAX_PIXELS=0`），并将 `2×32GB` 默认 `auto` 调整为更稳妥的多模态安全余量（`extreme`: `HBM_BLOCKS=192 / KV_MEMORY_BYTES=7.5 GiB`，实测 24 路并发 3000×4000 高清图 24/24 HTTP 200 零 OOM；`balanced`: `HBM_BLOCKS=200 / KV_MEMORY_BYTES=10.0 GiB`，总 KV `~3.57M`；纯文本极限压测仍可显式传 `HBM_BLOCKS=352 KV_MEMORY_BYTES=11811160064` 或 `HBM_BLOCKS=360 KV_MEMORY_BYTES=12884901888`）。
> - **`extreme` (`--use-replayssm`) 768-token 边界保护**：当 `USE_REPLAYSSM=1` 时默认切换 `--no-enable-prefix-caching --mamba-cache-mode none`（避免解码跨过 `768` 块边界时 `align` 缓存破坏 GDN/PLE 状态；可通过 `ENABLE_PREFIX_CACHING=0|1` 手动控制）。
> - **升级方式**：只需 `git pull` 更新脚本并重启容器（`scripts/start_docker.sh` 现已自动将本地 `serve_qwen4_dva.sh` 挂载覆盖进容器，**无需重新拉取 Docker 镜像**）。

> **借鉴 [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV) 的冷热分层稀疏 KV 卸载思路，面向华为昇腾 Atlas 800I/T A2（Ascend 910B1 / 910B2 / 910B2C / 910B3 / 910B4 / 910B4-1）打造的 Qwen4 QSA v3 分层混合压缩 KV Cache 引擎 + DFlash2 块扩散投机解码 + GDN RecoverSSM & Pure-Cube WY-Gram 极速验证栈。**

在 **仅 2 张 Ascend 910B4（32GB）** 上即可为 **Qwen4-35B-A3B** 提供两种一键模式（同时兼容 [ljynhhzw/Qwen4-35B-A3B-w4a8](https://modelscope.cn/models/ljynhhzw/Qwen4-35B-A3B-w4a8) 量化权重与 [Qwen/Qwen4-35B-A3B](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B) 原版 BF16 权重）：

- **`PRESET=extreme`（v3 极速高并发模式 — Champion v4）**：**GDN RecoverSSM（`--use-replayssm`）** + **昇腾 Pure-Cube WY-Gram 验证核（`2.00×–2.37×`）** + **双轨混合 Align 状态机** + **分块持久化 `1,024-tok` 全图 ACLGraph GBSA** + **L1 HBM 零拷贝 BF16（`270K`）+ L2 Host DVA 正交 WHT-32 4-bit（`3.20×`）** + **DFlash2-7**，在 **2×32GB 910B4** 上实测：
  - **高并发吞吐暴涨 `2.47×`**：解除 v2/v3 的 `36` 并发 GDN 槽位瓶颈，全量解锁 **`128` 同时运行请求 + `1,024` token 全图 ACLGraph**——`C=64` 达 **`923.1–974.2 tok/s`**（p95 TTFT `4.51s`，快 `3.2×`）、`C=96` 达 **`1,253.6 tok/s`**（`2.16×`，p95 TTFT 快 `4.0×`）、**`C=128` 突破 `1,372.9 tok/s`**（相对 v2/v3 `556.4` 暴涨 **`2.47×`**，p95 TTFT 从 `38.58s` 降至 **`8.52s`（快 `4.5×`）**），`C=32` 达 **`786.4 tok/s`**（较 v1 `493.9` 提升 `+59.2%`）；
  - **单流解码稳定保持高水准**：Code **`93.0 tok/s`**（`accept=4.92`）、JSON **`90.9–95.2 tok/s`**（`accept=4.78–5.08`）、Reason **`70.8–82.9 tok/s`**（`accept=4.00–4.43`）、Chat **`56.6 tok/s`**（`accept=3.01`）；
  - **270K 全 HBM 热层 + `6.03M` 总 KV 容量**：RecoverSSM 将 GDN HBM 占用从 `4.88 GiB` 降至 `3.52 GiB`，释放的 `1.36 GiB` 全部反哺 L1 HBM 热层（`192 → 352` 块 = **`~270K` 零拷贝 BF16**），使 **`262K` 预填充暴涨 `+74.7%`（`4,970 → 8,682 tok/s`，TTFT 省 `22.5s`）**、`524K` 达 **`4,163 tok/s`（`+24.3%`，较 v1 `2.47×`）**、`948K` 达 **`2,753 tok/s`（`+11.5%`，省 `40.5s`）**；总 KV 容量达 **`6.03M tokens`（`5.75× 1M`）**，每卡 Host DRAM 仅 **`17.17 GiB`**（较 v1 省 `52.1%`），成功承载 **`40 路 × 131K = 5.23M` 同时活跃上下文（`40/40` 零 OOM，`agg_in = 5,812 tok/s`）**；
  - **100% 客观能力零损**：客观评测 **`Math 8/8, Code 4/4, JSON 4/4`（`16/16 = 100%`）**，全程极限压测后峰值显存仅 **`28.75 GiB / 卡`**，零 OOM / 零抢占。
- **`PRESET=balanced`（默认，向后 100% 兼容 v1）**：纯 BF16 零损 KV（`kv_mode=0`，`max_abs_diff = 0.000000`）+ `MTP-3`，自动继承 v2/v3 更快的 SIMD AscendC 核函数、多池 CoW 修复与零泄漏 1M Union 栈。

---

## v3 核心技术升级（含 v2 全量能力）

1. **Qwen4 GDN RecoverSSM 全链路打通 + 双轨混合 Align 状态机（`scripts/apply_qwen4_opt_patches.py`）**
   - **RecoverSSM（`--use-replayssm`）**：在 `qwen_gdn_recoverssm.py`、`qwen4_exp/model.py` 与 `qwen4_exp/cache_config.py` 中注册 `Qwen4Exp`/`Qwen4Moe`，为 GDN 块增加紧凑的 `r3` 回放槽位（`0.68 MiB`，完全容纳于已有 `1.50 MiB` 对齐页内），消除投机解码 `K=7` 时每请求额外拷贝 `7` 份完整 GDN 状态的瓶颈——仅用 **`GDN[512]`（`3.52 GiB`）即可同时运行 `128+` 请求**（v2 需 `GDN[864]=4.88 GiB` 仅支持 `36` 请求）；
   - **通用双轨混合 Align 状态机（`mamba_hybrid.py` + `mamba_attn.py`）**：针对同时包含 RecoverSSM 层（30 层 GDN）与普通 Mamba 层（1 层 PLE ShortConv）的混合架构，将 `num_accepted_tokens_gpu` 与 `_mamba_state_idx_gpu` 严格拆分为独立双轨，避免 GDN `commit_step` 清零破坏 PLE 状态对齐，并修复 `BaseMambaAttentionMetadataBuilder` 在非 5-tensor Mamba 层上的 `shapes[4]` 越界。

2. **昇腾 A2/A3 Pure-Cube + 1D 展开 WY-Gram RecoverSSM 验证核（`gdn_recoverssm_verify.py`）**
   - 利用短投机窗口（`K <= 8`）的精确代数 WY 恒等式：先用纯 **Cube 矩阵引擎** 一次性读取 BF16 检查点状态 $S_0\;[128,128]$ 计算 $[P, R] = S_0 [K^T, Q^T]$（彻底消除 8 遍全状态向量读写），再以纯 1D 连续向量展开计算 $8\times 8$ 因果 Gram 递推；
   - 在 Ascend 910B4 `NPUGraph` 内实测相比原生 Triton 验证核提速 **`2.00×–2.37×`**（`B=32: 17.56→8.77ms`, `B=64: 34.52→15.68ms`, `B=96: 51.41→21.69ms`, `B=128: 69.15→29.85ms`），相对 FP32 顺序参考最大误差仅 **`~6e-5`**（默认启用，可通过 `ASCEND_RECOVERSSM_CUBE_WY=0` 关闭）。

3. **分块持久化 ACLGraph GBSA + 3-Region GDN 紧凑后端（`qsa_dva_plugin.py`）**
   - **分块持久化 ACLGraph 元数据**：`patched_prepare_gbsa` 在 `rows > max_scratch_rows` 时自动生成持久化分块元数据元组供 `_run_dva_decode_span` 消费，**仅用 `256` 行 Scratch（`544 MiB` HBM）即可将 `FULL_DECODE_ONLY` ACLGraph 捕获上限从 `320` 扩至 `1,024` tokens（`C=128 × 8` 全图零回退 Eager）**；
   - **多池解耦 & 3-Region GDN 紧凑后端**：独立隔离 **QSA(`L1+L2`) / GDN(`r1+r2+r3`) / PLE / 5×无填充 DraftSWA**，支持跨 L1(BF16)↔L2(WHT-4b) 片上 NPU 转码 CoW 与零泄漏迭代 1M Union 栈。

4. **自研纯向量 SIMD AscendC 核函数（`csrc/qsa_dva_kernels.cpp`，7 种运行时 KV 模式）**
   - 2D 自适应 AIV 团队调度 + 真 3 级硬件双缓冲流水线（`MTE2 || VEC || MTE3`），`block_table` UB 命中率 `87.5%`，预编译全 6 款 910B 芯片（`ascend910b1 / b2 / b2c / b3 / b4 / b4-1`）：

     | `kv_mode` | 名称 | L1 HBM 格式 | L2 Host DVA 格式 | L2 压缩率 | L1/L2 精度特征 | 推荐场景 |
     |---:|---|---|---|---:|---|---|
     | `0` | `BF16`（默认） | 零拷贝 BF16 | BF16 | `1.00×` | L1/L2 100% Bit-Exact | 严格零损基线（`balanced`） |
     | `1` | `INT8_G32` | INT8 Group-32 | INT8 Group-32 | `1.78×` | ~40 dB SNR | 全层高保真压缩 |
     | `2` | `K8V4_TQ` | K8 / V4-WHT32 | K8 / V4-WHT32 | `2.29×` | K ~40 dB / V ~22 dB | 全层高容量压缩 |
     | `3` | `K4V4_TQ` | K4/V4-WHT32 | K4/V4-WHT32 | `3.20×` | K/V ~22 dB (cos 0.997) | 极限全层容量 |
     | `4` | `HYB_INT8` | **零拷贝 BF16** | INT8 Group-32 | `1.78×` | **L1 Bit-Exact** + L2 ~40 dB | 高并发 + 几乎无损 L2 |
     | `5` | `HYB_K8V4` | **零拷贝 BF16** | K8 / V4-WHT32 | `2.29×` | **L1 Bit-Exact** + L2 K8/V4 | 高并发 + 2.3× L2 提速 |
     | **`6`** | **`HYB_K4V4`（推荐）** | **零拷贝 BF16** | **WHT-32 4-bit K+V** | **`3.20×`** | **L1 Bit-Exact** + L2 cos 0.997 | **帕累托最优（`extreme`）** |

5. **DFlash2 块扩散投机解码 + 上游 `vllm` / `vllm-ascend` 补丁 + 可选 `W8A8_DYNAMIC` GDN 叠加层**
   - 完整集成 `vllm#72364`（DFlash2 `block_input`）、`vllm-ascend#22253`（SWA+FA3）、`#25956`（`index_select`）、`#24887`（Triton `qsa_sigmoid_mul_`）、QSA 环形容量 LCM 对齐、多池 `KVCacheBlockCopy.kv_cache_group_id` 与 910B 原生 CANN `npu_add_rms_norm`；
   - 配套 [`scripts/build_w8a8_gdn_overlay.py`](./scripts/build_w8a8_gdn_overlay.py)：45 秒无损原盘将 90 个 GDN 投影量化为 `W8A8_DYNAMIC`（省 `1.003 GB` HBM，均值 SNR `34.85 dB`）。

```
                     ┌────────────────────────────────────────────────────────────┐
                     │         vLLM-Ascend EngineCore (Multi-Pool v3)             │
                     │  • QSA Pool: O(1) TieredFreeBlockQueue (L1 270K -> L2)     │
                     │  • RecoverSSM GDN[512] (128+ Running) + Dual-Track Align   │
                     │  • Independent Pools: PLE[512] / 5×DraftSWA[1024] + CoW    │
                     └─────────────────────────────┬──────────────────────────────┘
                                                   ▼
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│             Ascend 910B NPU (Chunked FULL_DECODE_ONLY ACLGraph <= 1,024 tok!)               │
│  ┌───────────────────────────────┐   ┌───────────────────────────────────────────────────┐  │
│  │ HBM (Always Resident)         │   │ Custom AscendC SIMD + Pure-Cube WY-Gram Kernels   │  │
│  │ • W4A8 (+W8A8-GDN) Weights    │   │ • Cube-WY RecoverSSM Verify (2.00x-2.37x @ B=128) │  │
│  │ • DFlash2-7 / MTP-3 Head      │◄─►│ • 2D Adaptive Team + 3-Stage Pipeline (M2|V|M3)   │  │
│  │ • QSA Indexer (r4+r5: 3.84G)  │   │ • L1: Zero-Copy BF16 GBSA (270K covers 262K!)     │  │
│  │ • RecoverSSM GDN[512] (3.52G) │   │ • L2: On-the-fly WHT-32 4-bit / INT8 Quant/Deq    │  │
│  │ • L1 Hot BF16 KV (352=270K!)  │   │ • Chunked 256-row Scratch (544 MiB -> 1024 Graph) │  │
│  └───────────────────────────────┘   └─────────────────────────┬─────────────────────────┘  │
└────────────────────────────────────────────────────────────────┼────────────────────────────┘
                                                                 │ PCIe Direct DVA (3.06x BW)
                                                                 ▼
                                        ┌──────────────────────────────────────────────────┐
                                        │    Host DRAM (2MB HugePages via MemFabric)       │
                                        │  • L2 Compressed KV: 7,502 blks = 5.76M tokens   │
                                        │  • Only 17.17 GiB/card (52.1% less than BF16!)   │
                                        └──────────────────────────────────────────────────┘
```

---

## 实测性能与精度（Atlas 800I A2, 同机空闲 2× Ascend 910B4 32GB）

全部指标在同一台 **2× Ascend 910B4 (32GB)** 上通过 [`tests/bench_extreme.py`](./tests/bench_extreme.py) 受控对比实测：

### 1. 容量、并发槽位与显存/内存开销

| 指标 | v1 生产等价基线<br>(`BF16 KV + MTP-3`) | v2 Champion v3<br>(`HYB_K4V4 + DFlash2-7`) | **v3 Champion v4 (`PRESET=extreme`)**<br>(`+ RecoverSSM + Cube-WY + 1024 Graph`) | 相对 v2 / v1 提升 |
|---|---:|---:|---:|---:|
| **总 KV 上下文容量** | `3.67M` tok (`3,188` blk) | `5.88M` tok (`7,661` blk) | **`6.03M` tok (`7,854` blk, `5.75× 1M`)** | **`+2.5%` / `1.64×`** |
| **L1 HBM 零拷贝 BF16 热层** | `~415K` tok (`360` blk) | `~147K` tok (`192` blk) | **`~270K` tok (`352` blk, 完整覆盖 262K!)** | **`1.83×` vs v2** |
| **最大同时 Running 请求数** | `22` reqs (`GDN[384]`) | `36` reqs (`GDN[864]`) | **`128` reqs 全解锁 (`GDN[512]` RecoverSSM)** | **`3.56×` / `5.82×`** |
| **FULL ACLGraph 捕获上限** | `~256` tok | `320` tok (`C=40×8`) | **`1,024` tok (`C=128×8`, 仅 544 MiB Scratch)** | **`3.20×` vs v2** |
| **GDN HBM 占用（每卡）** | `4.64 GiB` | `4.88 GiB` | **`3.52 GiB`** | **省 `1.36 GiB/卡`** |
| **L2 Host DRAM 占用（每卡）** | `35.87 GiB` | `17.10 GiB` | **`17.17 GiB`** | **较 v1 省 `52.1%`** |
| **极限压测后峰值 HBM（每卡）** | `~29.76 GiB` | `29.28 GiB` | **`28.75 GiB`（零 OOM / 零抢占）** | **反降 `0.53–1.01 GiB`** |

### 2. 单流解码与高并发吞吐（`C=1..128`，100% HTTP 200）

| 维度 | v1 生产等价基线 | v2 Champion v3 | **v3 Champion v4** | 相对 v2 / v1 |
|---|---:|---:|---:|---:|
| **单流 Code (`out=512`)** | `59.1 tok/s` | `91.5 tok/s` (`acc 4.44`) | **`93.0 tok/s`** (`acc 4.92`) | **`+1.6%` / `+57.4%`** |
| **单流 JSON (`out=512`)** | `64.2 tok/s` | `103.0 tok/s` (`acc 5.07`) | **`90.9–95.2 tok/s`** (`acc 4.78–5.08`) | `-7.6%` / **`+48.3%`** |
| **单流 Reason (`out=512`)** | `54.7 tok/s` | `83.7 tok/s` (`acc 4.06`) | **`70.8–82.9 tok/s`** (`acc 4.00–4.43`) | `-1.0%` / **`+51.5%`** |
| **单流 Chat (`out=512`)** | `49.3 tok/s` | `55.4 tok/s` (`acc 2.68`) | **`56.6 tok/s`** (`acc 3.01`) | **`+2.2%` / `+14.8%`** |
| **并发 `C=1`（总 / 单用户）** | — | `57.0` / `78.0 tok/s` | **`61.0–64.5` / `89.2–94.9 tok/s`** | **`+7%–13%` / `+14%–22%`** |
| **并发 `C=8`（总 / 单用户）** | `253.7` / `40.6 tok/s` | `309.2` / `75.3 tok/s` | **`308.0` / `70.7 tok/s`** (`p95 2.15s`) | 持平 / **`+21.4%`** |
| **并发 `C=16`（总 / 单用户）** | `467.5` / `38.2 tok/s` | `553.0` / `63.3 tok/s` | **`517.6` / `60.9 tok/s`** (`p95 2.24s`) | `-6.4%` / **`+10.7%`** |
| **并发 `C=32`（总 / 单用户）** | `493.9` / `25.3 tok/s` | `779.5` / `45.0 tok/s` | **`786.4` / `42.6 tok/s`** (`p95 3.08s`) | **`+0.9%` / `+59.2%`** |
| **并发 `C=64`（总 / p95 TTFT）** | `499.5` / `p50 9.26s` | `626.3` / `p95 14.47s` | **`923.1–974.2 tok/s` / `p95 4.51s`** | **`+47%–56%`（p95 快 `3.2×`）** |
| **并发 `C=96`（总 / p95 TTFT）** | 上限 64 | `579.2` / `p95 26.48s` | **`1,253.6 tok/s` / `p95 6.57s`** | **`2.16×`（p95 快 `4.0×`）** |
| **并发 `C=128`（总 / p95 TTFT）** | 上限 64 | `556.4` / `p95 38.58s` | **`1,372.9 tok/s` / `p95 8.52s`** | **`2.47×`（p95 快 `4.5×`）** |

### 3. 超长上下文（32K–948K）、NIAH 与 `5.23M` 并发容量压测

| 测试项 | v1 生产等价基线 | v2 Champion v3 | **v3 Champion v4** | 相对 v2 / v1 |
|---|---:|---:|---:|---:|
| **32K Prefill / Decode** | `8,468` (`3.87s`) / `48.7` | `8,886` (`3.69s`) / `51.4` | **`8,704 tok/s` (`3.77s`) / `50.6 tok/s` / NIAH PASS** | 持平 / **`+2.8%`** |
| **131K Prefill / NIAH** | `8,472` (`15.45s`) / PASS | `9,274` (`14.11s`) / PASS | **`9,229 tok/s` (`14.18s`) / `35.5` dec / NIAH PASS** | 持平 / **`+8.9%`** |
| **262K Prefill（全 HBM L1!）** | `7,594` (`34.45s`) / PASS | `4,970` (`52.64s`) / PASS | **`8,682 tok/s` (`30.13s`) / `38.2` dec** *(220K 中性词 NIAH PASS)* | **`+74.7%`（省 `22.5s`）** |
| **524K Prefill（L1+L2 DVA）** | `1,686` (`310.3s`) / PASS | `3,348` (`156.3s`) / PASS | **`4,163 tok/s` (`125.7s`) / `36.2` dec / NIAH PASS** | **`+24.3%` / `2.47×`（省 `185s`）** |
| **948K（近 1M）Prefill / Decode** | 未测 | `2,468` (`384.1s`) / `48.8` | **`2,753 tok/s` (`343.7s`) / `44.5 tok/s`** | **`+11.5%`（省 `40.5s`）** |
| **并发超长容量压力** | 超总池上限 (`3.67M`) | `32×131K = 4.19M`<br>(`32/32`, `4,699 tok/s`) | **`40×131K = 5.23M` 活跃 tok**<br>(**`40/40` 全过, `agg_in 5,812 tok/s`, 峰值 HBM `28.75 GiB`**) | **`+25%` 活跃池 / `+23.7%` 吞吐** |
| **客观能力测试（Math/Code/JSON）** | `8/8, 4/4, 4/4` | `8/8, 4/4, 4/4` | **`8/8, 4/4, 4/4`（16/16 = 100%）** | **零客观能力损失** |

---

## 快速开始（3 步启动）

### 第 1 步：拉取国内免墙 CNB 镜像（`linux/arm64` 鲲鹏开箱即用）

> 已预编译全 6 款昇腾 910B SoC（`ascend910b1 / b2 / b2c / b3 / b4 / b4-1`）的 7-模式 SIMD AscendC 核函数，以及全套 DFlash2 / GDN RecoverSSM / Pure-Cube WY-Gram / Dual-Track Align / Chunked ACLGraph 补丁。
> **若本地已有 `v0.34.0rc1-qwen4moe`，本次仅需增量下载 `1.96 MiB`！**
> 镜像摘要（Digest）：`sha256:51e71a575f89f32070422ee4e15c9b3746dfae21c480187e10f12ab8dea81c49`（`linux/arm64`）

```bash
docker pull docker.cnb.cool/shabbywhineyear/buddhahouse/vllm-ascend:v0.34.0rc1-qwen4moe-dva-v3
# （注：浮动标签 :v0.34.0rc1-qwen4moe-dva 亦已同步指向同一向后兼容 v3 镜像）
```

### 第 2 步：克隆脚本仓库（及可选准备 DFlash2 / W8A8-GDN 叠加层）

```bash
git clone https://github.com/ShabbyWhineYear/qwen4-ascend-dva-kv.git
cd qwen4-ascend-dva-kv

# [可选，开启 extreme 模式推荐] 生成无损原盘的 W8A8-GDN 叠加层（硬链接分片 7..17，~45 秒，省 1.0 GB 显存）
python3 scripts/build_w8a8_gdn_overlay.py \
  --src /data/models/Qwen4-35B-A3B-w4a8 \
  --dst /data/models/Qwen4-35B-A3B-w4a8-opt
```

### 第 3 步：一键启动

**模式 A — Extreme Champion v4（推荐追求极致并发 / `1,372.9 tok/s @ C=128` / `270K` L1 HBM / `6.03M` 容量 / 仅需 18 GiB/卡 HugePages）：**
```bash
PRESET=extreme \
MODEL_DIR=/data/models/Qwen4-35B-A3B-w4a8-opt \
DFLASH_DIR=/data/models/Qwen4-35B-A3B-Dflash2 \
NPU_DEVICES=0,1 \
PORT=8000 \
DVA_GB=24 \
bash scripts/start_docker.sh
```
*(若暂未下载 `RadixArk/Qwen4-35B-A3B-Dflash2`，省略 `DFLASH_DIR` 即可自动搭配 `MTP-3` + `RecoverSSM` + `HYB_K4V4` 运行；也可直接指向原版 `Qwen4-35B-A3B-w4a8`。)*

**模式 B — Balanced 纯 BF16 零损模式（默认，100% 兼容 v1）：**
```bash
MODEL_DIR=/data/models/Qwen4-35B-A3B-w4a8 \
NPU_DEVICES=0,1 \
PORT=8000 \
DVA_GB=36 \
HBM_BLOCKS=auto \
bash scripts/start_docker.sh
```

### 持久化宿主机 HugePages（生产建议）
```bash
# Extreme HYB_K4V4 模式（2×24 GiB + 2 GiB 余量 = 50 GiB -> 25600 个 2MB 大页即足够 6.03M 上下文！）
echo "vm.nr_hugepages = 25600" | sudo tee /etc/sysctl.d/99-qsa-dva-hugepages.conf
sudo sysctl -p /etc/sysctl.d/99-qsa-dva-hugepages.conf
```

---

## 核心环境变量旋钮

| 环境变量 | `balanced` 默认值 | `extreme` 默认值 | 说明 |
|---|---|---|---|
| `QWEN4_QSA_DVA_OFFLOAD` | `1` | `1` | 总开关：`1` 启用分层 DVA；`0` 完全退回原生纯 HBM |
| `QWEN4_PRESET` (`PRESET`) | `balanced` | `extreme` | 一键预设（仍允许单参数细粒度覆盖） |
| `QWEN4_QSA_KV_MODE` (`KV_MODE`) | `0` (`BF16`) | `6` (`HYB_K4V4`) | `0..6` 七种 KV 精度与分层压缩模式 |
| `QWEN4_SPEC_MODE` (`SPEC_MODE`) | `mtp` | `dflash`（有 `DFLASH_DIR` 时） | 投机解码：`mtp` / `dflash` / `none` |
| `QWEN4_USE_REPLAYSSM` (`USE_REPLAYSSM`) | `0` | `1` | 开启 `--use-replayssm`（GDN RecoverSSM + 双轨 Align） |
| `ASCEND_RECOVERSSM_CUBE_WY` | `1` | `1` | 昇腾 A2/A3 Pure-Cube WY-Gram 验证核（`B>=16` 自动提速 `2.0–2.37×`） |
| `QWEN4_MAMBA_SSM_DTYPE` | `auto` | `bfloat16` | GDN SSM 状态精度（`bfloat16` 显存减半、零客观损失） |
| `QWEN4_QSA_DVA_GB` (`DVA_GB`) | `36` | `36`（实占 `17.17`） | 每张 NPU 的 L2 Host-DRAM DVA 上限（GiB） |
| `QWEN4_QSA_DVA_HBM_BLOCKS` | `auto` (`320`) | `auto` (`352`) | L1 HBM 热 KV 块数（`extreme` 下 `352` 块 = `~270K` 零拷贝 BF16） |
| `QWEN4_QSA_DVA_GDN_BLOCKS` | `384` | `512`（RecoverSSM） | 独立 GDN HBM 状态池块数（`512` 配合 RecoverSSM 支持 `128+` 同时运行） |
| `QWEN4_QSA_DVA_PLE_BLOCKS` | `1024` | `512` | 独立 PLE ShortConv 状态池块数 |
| `QWEN4_QSA_DVA_DRAFT_BLOCKS` | `1536` | `1024` | DFlash2 每层独立无填充 SWA 块数（5 层合计仅 `0.31 GiB`） |
| `QWEN4_QSA_DVA_SCRATCH_ROWS` | `256` | `256` | 分块持久化 ACLGraph GBSA Scratch 行数（`544 MiB` 支撑 `1,024` token 全图） |

---

## 回归测试与端到端压测

```bash
# 1. 单卡运行全 7 模式（0..6）AscendC 核函数 + 真实 MemFabric DVA + NPUGraph 单元测试
python3 /opt/qsa_dva/tests/test_hybrid_kernels.py

# 2. 对上线服务运行完整单流 / 并发(1..128) / 超长 NIAH(32K..948K) / 40×131K 容量 / 客观质量压测
python3 tests/bench_extreme.py \
  --url http://127.0.0.1:8000 \
  --concurrency 1,4,8,16,32,64,96,128 \
  --lengths 32768,131072,262144,524288,948000 \
  --capacity 40x131072 \
  --out results_v4.json
```

---

## 相关资源与致谢

- **核心思路来源**：感谢 MiniMax 团队开源 **[MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)**；同时借鉴了 TurboQuant 正交 Walsh-Hadamard 旋转压缩、RadixArk **[DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** 块扩散投机解码以及 vLLM-Ascend GDN RecoverSSM / WY 代数分块思想。
- **配套量化权重（ModelScope）**：[ljynhhzw/Qwen4-35B-A3B-w4a8](https://modelscope.cn/models/ljynhhzw/Qwen4-35B-A3B-w4a8)（含全套 6 项 EvalScope 权威客观基准验证，GPQA-Diamond `86.87%` vs 原版 `86.9%`）。
- **基础框架与上游社区**：感谢通义千问团队开源 [Qwen/Qwen4-35B-A3B](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B)，以及 vLLM、vLLM-Ascend、MemFabric 与 ModelSlim 社区。
- **许可证**：[Apache License 2.0](./LICENSE)。

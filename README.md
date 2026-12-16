# Qwen4-Ascend-DVA-KV (v2)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Platform: Atlas 800I/T A2](https://img.shields.io/badge/Platform-Atlas%20800I%2FT%20A2%20(910B1--B4)-red.svg)]()
[![KV Modes: Pure BF16 & Hybrid WHT-4bit](https://img.shields.io/badge/KV%20Engine-BF16%20%2F%20Hybrid%20WHT--4bit%20(3.20x)-brightgreen.svg)]()
[![Spec Decode: MTP-3 & DFlash2-7](https://img.shields.io/badge/Spec%20Decode-MTP--3%20%2F%20DFlash2--7-orange.svg)]()

> **借鉴 [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV) 的冷热分层稀疏 KV 卸载思路，面向华为昇腾 Atlas 800I/T A2（Ascend 910B1 / 910B2 / 910B2C / 910B3 / 910B4 / 910B4-1）打造的 Qwen4 QSA v2 分层混合压缩 KV Cache 引擎 + DFlash2 块扩散投机加速栈。**

在 **仅 2 张 Ascend 910B4（32GB）** 上即可为 **Qwen4-35B-A3B** 提供两种一键模式（同时兼容 [ljynhhzw/Qwen4-35B-A3B-w4a8](https://modelscope.cn/models/ljynhhzw/Qwen4-35B-A3B-w4a8) 量化权重与 [Qwen/Qwen4-35B-A3B](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B) 原版 BF16 权重）：

- **`PRESET=extreme`（v2 极速高并发模式 — Champion v3）**：**L1 HBM 零拷贝原生 BF16 + L2 Host DVA 正交 WHT-32 4-bit（`3.20×`）** + **DFlash2-7** + **BF16 GDN SSM** + **多池解耦（GDN `864` / 5× 独立无填充 DraftSWA）**，在 **2×32GB 910B4** 上实测：
  - 单流解码最高 **`103.0 tok/s`**（JSON `+60.4%`、Code `91.5 tok/s` `+54.8%`、Reason `83.7 tok/s` `+53.0%`）；
  - 并发吞吐峰值 **`779.5 tok/s`（`C=32`，`+57.8%`）**、`C=64` **`626.3 tok/s`**（TTFT `3.19s`，快 **`2.9×`**），平稳扩展至 **`C=128`（`556.4 tok/s`）**，最大同时运行请求数 **`36`（`1.64×`）**；
  - 总 KV 容量 **`5.88M tokens`（`5.6× 1M`，较 v1 再扩容 `1.60×`）**，而每卡 Host DRAM 仅需 **`17.10 GiB`**（**节省 `52.3%` 宿主机内存**），成功承载 **`32 路 × 131K = 4.19M` 同时活跃上下文（`32/32` 零 OOM）**；
  - `131K` 预填充 **`9,274 tok/s`**、`524K` 跨层预填充 **`3,348 tok/s`（`1.99×` 提速，省 `154s`）**、**`948K`（近 1M）大海捞针精确召回**，客观能力评测 **`Math 8/8, Code 4/4, JSON 4/4`（100%）**。
- **`PRESET=balanced`（默认，向后 100% 兼容 v1）**：纯 BF16 零损 KV（`kv_mode=0`，`max_abs_diff = 0.000000`）+ `MTP-3`，自动继承 v2 **`2.0–2.4×`** 更快的 SIMD AscendC 核函数、多池 CoW 修复与零泄漏 1M Union 栈。

---

## v2 核心技术升级

1. **自研纯向量 SIMD AscendC 核函数（`csrc/qsa_dva_kernels.cpp`）**
   - **2D 自适应 AIV 团队调度 + 块连续行归属**：单请求多投机 token（如 DFlash2 的 8 token）绑定至同一 AIV 核，`block_table` UB 缓存命中率 **`87.5%`**；
   - **真 3 级硬件双缓冲流水线（`MTE2 || VEC || MTE3`）**：零 `V_S` 标量同步屏障、零标量循环，64-lane SIMD 4-token 批处理反量化与正交 32 点 Walsh-Hadamard 变换（WHT-32）完全隐藏在搬运流水线内；
   - **7 种运行时可选 KV 存储/压缩模式（`QWEN4_QSA_KV_MODE=0..6`）**：

     | `kv_mode` | 名称 | L1 HBM 格式 | L2 Host DVA 格式 | L2 压缩率 | L1/L2 精度特征 | 推荐场景 |
     |---:|---|---|---|---:|---|---|
     | `0` | `BF16`（默认） | 零拷贝 BF16 | BF16 | `1.00×` | L1/L2 100% Bit-Exact | 严格零损基线（`balanced`） |
     | `1` | `INT8_G32` | INT8 Group-32 | INT8 Group-32 | `1.78×` | ~40 dB SNR | 全层高保真压缩 |
     | `2` | `K8V4_TQ` | K8 / V4-WHT32 | K8 / V4-WHT32 | `2.29×` | K ~40 dB / V ~22 dB | 全层高容量压缩 |
     | `3` | `K4V4_TQ` | K4/V4-WHT32 | K4/V4-WHT32 | `3.20×` | K/V ~22 dB (cos 0.997) | 极限全层容量 |
     | `4` | `HYB_INT8` | **零拷贝 BF16** | INT8 Group-32 | `1.78×` | **L1 Bit-Exact** + L2 ~40 dB | 高并发 + 几乎无损 L2 |
     | `5` | `HYB_K8V4` | **零拷贝 BF16** | K8 / V4-WHT32 | `2.29×` | **L1 Bit-Exact** + L2 K8/V4 | 高并发 + 2.3× L2 提速 |
     | **`6`** | **`HYB_K4V4`（推荐）** | **零拷贝 BF16** | **WHT-32 4-bit K+V** | **`3.20×`** | **L1 Bit-Exact** + L2 cos 0.997 | **帕累托最优（`extreme`）** |

2. **DFlash2 块扩散投机解码 + 上游 `vllm` / `vllm-ascend` 补丁移植（`scripts/apply_qwen4_opt_patches.py`）**
   - `vllm#72364`：`Qwen4Exp` DFlash2/DSpark 支持、`EagleModelMixin` / `SupportsEagle3` 与精确 `block_input` 辅助隐状态捕获（适配 `RadixArk/Qwen4-35B-A3B-Dflash2`）；
   - `vllm-ascend#22253`：DFlash2 `SlidingWindowSpec` 分类与 `Qwen4Exp`/`Qwen4Moe` FA3 路由；
   - `vllm-ascend#25956`：DFlash2 `torch.index_select` 码本行查表加速；
   - `vllm-ascend#24887`：融合原位 Triton QSA 输出门控激活 `qsa_sigmoid_mul_`；
   - 通用增强：QSA 环形缓冲区容量纳入混合块大小 LCM 对齐（支持 BF16 GDN + DFlash2-7 导出 `block_size=768`）、`KVCacheBlockCopy.kv_cache_group_id` 多池 CoW 标记、Ascend 910B 原生 CANN `npu_add_rms_norm`。

3. **多池解耦 KV 协调器 & 零泄漏 1M Union 栈（`qsa_dva_plugin.py`）**
   - 独立隔离 **QSA(`L1+L2`) / GDN / PLE / 5×独立无填充 DraftSWA**（`unpadded_page_size_bytes` 将 `5×1536` 草稿池从 `2.8 GiB` 降至 `0.47 GiB`），支持跨 L1(BF16)↔L2(压缩) 片上 NPU 转码 CoW 拷贝；
   - 将 L2 Prefill `union_gbsa` 改为**零泄漏有界迭代栈**，释放临时排序索引张量，彻底消除 `max_num_batched_tokens=8192` 下 1M 上下文预填充 OOM。

4. **可选 `W8A8_DYNAMIC` GDN 离线叠加层（`scripts/build_w8a8_gdn_overlay.py`）**
   - 零拷贝硬链接原 `Qwen4-35B-A3B-w4a8` 分片 `00007..00017`，仅将全部 90 个 GDN 投影权重（`2.023 GB` BF16）量化为 ModelSlim `W8A8_DYNAMIC`（节省 **`1.003 GB`**，最低 SNR `31.81 dB`、均值 `34.85 dB`，45 秒生成且零破坏原权重）。

```
                     ┌───────────────────────────────────────────────────────┐
                     │        vLLM-Ascend EngineCore (Multi-Pool v2)         │
                     │  • QSA Pool: O(1) TieredFreeBlockQueue (L1 -> L2)     │
                     │  • Independent Bounded Pools: GDN / PLE / 5×DraftSWA  │
                     │  • Pool-Aware CoW Copy (incl. L1 BF16 <-> L2 WHT-4b)  │
                     └──────────────────────────┬────────────────────────────┘
                                                ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                    Ascend 910B NPU (FULL_DECODE_ONLY ACLGraph <= 320)                  │
│  ┌────────────────────────────┐   ┌─────────────────────────────────────────────────┐  │
│  │ HBM (Always Resident)      │   │ Custom Pure-Vector SIMD AscendC (qsa_dva_ops)   │  │
│  │ • W4A8 (+W8A8-GDN) Weights │   │ • 2D Adaptive Team + 3-Stage Pipeline (M2|V|M3) │  │
│  │ • DFlash2-7 / MTP-3 Head   │◄─►│ • L1: Zero-Copy BF16 GBSA & Coalesced Burst DMA │  │
│  │ • QSA Indexer (r4+r5)      │   │ • L2: On-the-fly WHT-32 4-bit / INT8 Quant/Deq  │  │
│  │ • BF16 GDN[864] (36 reqs)  │   │ • Zero-Leak Iterative Union Stack (1M @ B=8192) │  │
│  │ • L1 Hot BF16 KV (~147K)   │   └───────────────────────┬─────────────────────────┘  │
│  └────────────────────────────┘                           │ PCIe Direct DVA (3.06× BW) │
└───────────────────────────────────────────────────────────┼────────────────────────────┘
                                                            ▼
                                     ┌──────────────────────────────────────────────┐
                                     │   Host DRAM (2MB HugePages via MemFabric)    │
                                     │ • L2 Compressed KV: 7,469 blks = 5.74M tok   │
                                     │ • Only 17.10 GiB/card (52% less than BF16!)  │
                                     └──────────────────────────────────────────────┘
```

---

## 实测性能与精度（Atlas 800I A2, 同机空闲 2× Ascend 910B4 32GB）

全部指标在同一台 **2× Ascend 910B4 (32GB)** 上通过 [`tests/bench_extreme.py`](./tests/bench_extreme.py) 受控对比实测：

### 1. 容量、并发槽位与显存/内存开销

| 指标 | v1 生产等价基线（BF16 KV + MTP-3） | v2 全层压缩 `K8V4_TQ` | **v2 Champion v3（`HYB_K4V4` + DFlash2-7）** | 相对基线提升 |
|---|---:|---:|---:|---:|
| **总 KV 上下文容量** | `3.67M` tok (`3,188` blk) | `6.11M` tok (`7,953` blk) | **`5.88M` tok (`7,661` blk)** | **`+60.2%` (`1.60×`)** |
| **最大同时 Running 请求数** | `22` reqs (`GDN[384]`) | `32` reqs (`GDN[768]`) | **`36` reqs (`GDN[864]`)** | **`+63.6%` (`1.64×`)** |
| **最大并发 (`max_num_seqs`)** | `64` | `128` | **`128`** | **`2.00×`** |
| **L2 Host DRAM 占用（每卡）** | `35.87 GiB` | `24.25 GiB` | **`17.10 GiB`** | **节省 `52.3%`** |
| **极限压测后峰值 HBM（每卡）** | `~29.76 GiB` | `31.92 GiB` | **`29.28 GiB`（零 OOM）** | **反降 `0.48 GiB`** |

### 2. 单流解码与高并发吞吐（`C=1..128`，100% HTTP 200）

| 维度 | v1 生产等价基线 | v2 `K8V4_TQ` | **v2 Champion v3（`HYB_K4V4`）** | 相对基线 |
|---|---:|---:|---:|---:|
| **单流 Code (`out=512`)** | `59.1 tok/s` | `97.3 tok/s` | **`91.5 tok/s`** (`accept=4.44`) | **`+54.8%`** |
| **单流 JSON (`out=512`)** | `64.2 tok/s` | `99.6 tok/s` | **`103.0 tok/s`** (`accept=5.07`) | **`+60.4%`** |
| **单流 Reason (`out=512`)** | `54.7 tok/s` | `88.3 tok/s` | **`83.7 tok/s`** (`accept=4.06`) | **`+53.0%`** |
| **单流 Chat (`out=512`)** | `49.3 tok/s` | `48.9 tok/s` | **`55.4 tok/s`** (`accept=2.68`) | **`+12.4%`** |
| **并发 `C=8`（总 / 单用户）** | `253.7` / `40.6 tok/s` | `290.7` / `72.8` | **`309.2` / `75.3 tok/s`** | **`+21.9%` / `+85.5%`** |
| **并发 `C=16`（总 / 单用户）** | `467.5` / `38.2 tok/s` | `300.5` / `52.7` | **`553.0` / `63.3 tok/s`** | **`+18.3%` / `+65.7%`** |
| **并发 `C=32`（总 / 单用户）** | `493.9` / `25.3 tok/s` | `483.4` / `29.2` | **`779.5` / `45.0 tok/s`** | **`+57.8%` / `+77.9%`** |
| **并发 `C=64`（总 / 单用户 / TTFT）** | `499.5` / `21.2` / `9.26s` | `451.8` / `21.3` | **`626.3` / `26.0` / `3.19s`** | **`+25.4%`（TTFT `2.9×` 更快）** |
| **并发 `C=96`（总 / 单用户）** | 上限 64 | `390.9` / `15.5` | **`579.2` / `22.3 tok/s`** | **新解锁** |
| **并发 `C=128`（总 / 单用户）** | 上限 64 | `403.9` / `17.0` | **`556.4` / `20.0 tok/s`** | **新解锁** |

### 3. 超长上下文（32K–948K）、1M NIAH 与 4.19M 并发容量压测

| 测试项 | v1 生产等价基线 | v2 `K8V4_TQ` | **v2 Champion v3（`HYB_K4V4`）** | 相对基线 |
|---|---:|---:|---:|---:|
| **32K Prefill / Decode** | `8,468 tok/s` (`3.87s`) / `48.7` | `4,652 tok/s` / `47.2` | **`8,886 tok/s` (`3.69s`) / `51.4 tok/s`** | **`+4.9%` / `+5.5%`** |
| **131K Prefill / NIAH** | `8,472 tok/s` (`15.45s`) / PASS | `4,080 tok/s` / PASS | **`9,274 tok/s` (`14.11s`) / PASS** | **`+9.5%`** |
| **262K Prefill / NIAH** | `7,594 tok/s` (`34.45s`) / PASS | `3,577 tok/s` / PASS | **`4,970 tok/s` (`52.64s`) / PASS** | L1+L2 混合 |
| **524K Prefill（L2 DVA）** | `1,686 tok/s` (`310.3s`) / PASS | `2,925 tok/s` / PASS | **`3,348 tok/s` (`156.3s`) / PASS** | **`1.99×` 提速（省 `154s`）** |
| **948K（近 1M）Prefill / NIAH** | 未测 | `2,239 tok/s` / FAIL | **`2,468 tok/s` (`384.1s`) / `48.8` dec / PASS** | **近 1M NIAH PASS** |
| **`32×131K` 并发超长压力** | 超总池上限 (`3.67M`) | `26/32` | **`32/32` 全部成功（`4.19M` 活跃 tok, `4,699 tok/s`）** | **单机承载 `4.19M` 活跃上下文** |
| **客观能力测试（Math/Code/JSON）** | `8/8, 4/4, 4/4` | `8/8, 4/4, 4/4` | **`8/8, 4/4, 4/4`（16/16 = 100%）** | **零客观能力损失** |

---

## 快速开始（3 步启动）

### 第 1 步：拉取国内免墙 CNB 镜像（`linux/arm64` 鲲鹏开箱即用）

> 已预编译全 6 款昇腾 910B SoC（`ascend910b1 / b2 / b2c / b3 / b4 / b4-1`）的 v2 7-模式 SIMD AscendC 核函数与全部框架补丁。
> **若本地已有 `v0.34.0rc1-qwen4moe`，本次仅需增量下载 `1.91 MiB`！**
> 镜像摘要（Digest）：`sha256:9e286570647286b3ac097085cb0cb92670285b90293afe0bd056f875f1de8c82`（`linux/arm64`）

```bash
docker pull docker.cnb.cool/shabbywhineyear/buddhahouse/vllm-ascend:v0.34.0rc1-qwen4moe-dva-v2
# （注：旧标签 :v0.34.0rc1-qwen4moe-dva 亦已同步指向同一向后兼容 v2 镜像）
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

**模式 A — Extreme Champion v3（推荐追求极致吞吐 / 128 并发 / 5.88M 容量 / 仅需 18 GiB/卡 HugePages）：**
```bash
PRESET=extreme \
MODEL_DIR=/data/models/Qwen4-35B-A3B-w4a8-opt \
DFLASH_DIR=/data/models/Qwen4-35B-A3B-Dflash2 \
NPU_DEVICES=0,1 \
PORT=8000 \
DVA_GB=24 \
bash scripts/start_docker.sh
```
*(若暂未下载 `RadixArk/Qwen4-35B-A3B-Dflash2`，省略 `DFLASH_DIR` 即可自动搭配 `MTP-3` + `HYB_K4V4` 运行；也可直接指向原版 `Qwen4-35B-A3B-w4a8`。)*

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
# Extreme HYB_K4V4 模式（2×24 GiB + 2 GiB 余量 = 50 GiB -> 25600 个 2MB 大页即足够 5.88M 上下文！）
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
| `QWEN4_MAMBA_SSM_DTYPE` | `auto` | `bfloat16` | GDN SSM 状态精度（`bfloat16` 显存减半、误差 `0.00000`） |
| `QWEN4_QSA_DVA_GB` (`DVA_GB`) | `36` | `36`（实占 `17.1`） | 每张 NPU 的 L2 Host-DRAM DVA 上限（GiB） |
| `QWEN4_QSA_DVA_HBM_BLOCKS` | `auto` (`320`) | `auto` (`192`) | L1 HBM 热 KV 块数（`extreme` 下 `192` 块 = `147K` 零拷贝 BF16） |
| `QWEN4_QSA_DVA_GDN_BLOCKS` | `384` | `864` | 独立 GDN HBM 状态池块数（`864` 支持 36 路并发运行） |
| `QWEN4_QSA_DVA_DRAFT_BLOCKS` | `1536` | `1536` | DFlash2 每层独立无填充 SWA 块数（5 层合计仅 `0.47 GiB`） |
| `QWEN4_QSA_DVA_SCRATCH_ROWS` | `256` | `320` | ACLGraph 共享解压缩 Scratch 行数上限 |

---

## 回归测试与端到端压测

```bash
# 1. 单卡运行全 7 模式（0..6）AscendC 核函数 + 真实 MemFabric DVA + NPUGraph 单元测试
python3 /opt/qsa_dva/tests/test_hybrid_kernels.py

# 2. 对上线服务运行完整单流 / 并发(1..128) / 超长 NIAH(32K..950K) / 32×131K 容量 / 客观质量压测
python3 tests/bench_extreme.py \
  --url http://127.0.0.1:8000 \
  --concurrency 1,4,8,16,32,64,96,128 \
  --lengths 32768,131072,262144,524288,950000 \
  --capacity 32x131072 \
  --out results_v2.json
```

---

## 相关资源与致谢

- **核心思路来源**：感谢 MiniMax 团队开源 **[MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)**；同时借鉴了 TurboQuant 正交 Walsh-Hadamard 旋转压缩与 RadixArk **[DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** 块扩散投机解码思想。
- **配套量化权重（ModelScope）**：[ljynhhzw/Qwen4-35B-A3B-w4a8](https://modelscope.cn/models/ljynhhzw/Qwen4-35B-A3B-w4a8)（含全套 6 项 EvalScope 权威客观基准验证，GPQA-Diamond `86.87%` vs 原版 `86.9%`）。
- **基础框架与上游社区**：感谢通义千问团队开源 [Qwen/Qwen4-35B-A3B](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B)，以及 vLLM、vLLM-Ascend、MemFabric 与 ModelSlim 社区。
- **许可证**：[Apache License 2.0](./LICENSE)。

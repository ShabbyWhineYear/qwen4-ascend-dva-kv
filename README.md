# Qwen4-Ascend-DVA-KV

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Platform: Atlas 800I/T A2](https://img.shields.io/badge/Platform-Atlas%20800I%2FT%20A2%20(910B1--B4)-red.svg)]()
[![Precision: Pure BF16 KV](https://img.shields.io/badge/KV%20Precision-Pure%20BF16%20(Bit--Exact)-brightgreen.svg)]()

> **借鉴 [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV) 的冷热分层稀疏 KV 卸载思路，面向华为昇腾 Atlas 800I/T A2（Ascend 910B1 / 910B2 / 910B2C / 910B3 / 910B4 / 910B4-1）打造的 Qwen4 QSA 双层热冷分层（L1 HBM + L2 Host-DRAM DVA）纯 BF16 零精度损失 KV Cache 引擎。**

在 **仅 2 张 Ascend 910B4（32GB）** 上即可为 **Qwen4-35B-A3B** 原生解锁 **`1M (1,048,576)` 上下文 + `3,744,271 tokens`（`3.57× 1M`）超大纯 BF16 KV 池 + `MTP-3`**（对比原生双卡纯 HBM 的 `793K` / `512K` 扩容 **4.7×**），同时兼容 **W4A8 量化权重**（[ljynhhzw/Qwen4-35B-A3B-w4a8](https://modelscope.cn/models/ljynhhzw/Qwen4-35B-A3B-w4a8)）与**官方原版 BF16 权重**（[Qwen/Qwen4-35B-A3B](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B)）。

---

## 为什么做这个项目？（参考 [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV) 的昇腾 910B 落地）

- **架构灵感来源**：本项目核心设计参考了 MiniMax 开源的 **[MFlashKV](https://github.com/MiniMax-AI/MFlashKV)**。MFlashKV 在华为昇腾 **950DT** 平台上利用灵衢（UB/UDMA/URMA）互联与内核态驱动直驱裸 NVMe SSD，将大体积冷 KV Cache 卸载出昂贵的 HBM。
- **针对 Atlas 800I/T A2（昇腾 910B）的工程重构**：
  1. 昇腾 910B 不具备 950DT 的灵衢 UB 直驱裸 NVMe 能力；
  2. Qwen4 的 **QSA（Qwen Sparse Attention）** 属于**逐层动态现算稀疏索引**（每层 LightningIndexer 实时选出 top-2048 token），无法提前跨层预取，走普通 SSD 会直接暴露毫秒级 I/O 延迟；
  3. 但 Qwen4-35B-A3B 的 KV 显存结构天然适合分层：**占 KV 总量 `92.6%` 的全注意力主 KV（`QSA_MAIN`，10 target + 1 MTP 层）每次解码仅稀疏访问 `<= 2048 tokens`（约 `2 MB/层`）**，而真正需要全量高频扫描的稀疏索引（`QSA_RAW` / `QSA_COMPRESSED`）仅占 **`~7.4%`**。
- **因此我们落地了「L1 HBM 热层 + L2 Host-DRAM DVA 冷层」双层引擎**：
  - **HBM 常驻**：100% 稀疏索引（`r4 + r5`）、独立有界 `GDN/PLE` 状态池、以及 **`L1 HBM` 热主 KV 池**（日常中短/单路长上下文零 PCIe 开销，Prefill 走零拷贝直通 CANN GBSA）；
  - **Host DRAM DVA 外置（`L2`）**：通过 MemFabric 将宿主机 `2MB HugePages` 物理内存直接映射到 NPU AIV 虚拟地址空间（DVA），超大并发或超长上下文（> L1 容量）自动无缝溢出到 `L2`，可按宿主机内存弹性扩容至 `3.74M` 甚至 `10M+` tokens；
  - **自研 AscendC AIV 核函数（`csrc/qsa_dva_kernels.cpp`）**：全链路在 `FULL_DECODE_ONLY` ACLGraph 内零 CPU 同步执行，支持 L1 HBM 连续突发合并写入 + L2 Host DVA 4-token 交错 4 KB PCIe 突发读写 + 单请求跨 L1/L2 透明混合 Gather，**100% 纯 BF16 逐 bit 等价（`max_abs_diff = 0.000000`）**。

```
                     ┌─────────────────────────────────────────┐
                     │   vLLM-Ascend EngineCore (Scheduler)    │
                     │  TieredFreeBlockQueue (O(1) L1-first!)  │
                     │   • QSA BlockPool: L1[0..H-1] -> L2[H..]│
                     │   • Bounded GDN/PLE HBM BlockPool       │
                     └────────────────────┬────────────────────┘
                                          ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                Ascend 910B NPU (FULL_DECODE_ONLY ACLGraph)                   │
│  ┌──────────────────────┐   ┌─────────────────────────────────────────────┐  │
│  │ HBM (Always Resident)│   │   Custom AscendC AIV Kernels (qsa_dva_ops)  │  │
│  │ • Weights + MTP-3    │   │ • kv_store: L1 HBM burst / L2 DVA 4-tok     │  │
│  │ • QSA Indexer (r4+r5)│◄─►│ • kv_gather_decode: Hybrid L1/L2 -> Scratch │  │
│  │ • Bounded GDN/PLE    │   │ • kv_gather_flat: Mixed L1/L2 Chunk Prefill │  │
│  │ • L1 Hot KV (e.g.415K│   │ • Zero-Copy L1 Prefill Fast Path (GBSA)     │  │
│  └──────────────────────┘   └──────────────────────┬──────────────────────┘  │
└────────────────────────────────────────────────────┼─────────────────────────┘
                                                     │ PCIe Direct DVA (No CPU Bounce)
                                                     ▼
                              ┌─────────────────────────────────────────────┐
                              │  Host DRAM (2MB HugePages via MemFabric)    │
                              │  • L2 Cold KV Pool (e.g. 36 GiB/card=3.34M) │
                              │  • 4-Token Interleaved [K0..K3, V0..V3] 4KB │
                              └─────────────────────────────────────────────┘
```

---

## 实测性能与精度（Atlas 800I A2, 2× Ascend 910B4 32GB, 纯 BF16 KV + MTP-3）

全部指标在同机 **2× Ascend 910B4 (32GB)**、`Qwen4-35B-A3B-w4a8`、纯 BF16 KV、开启 `MTP-3` 与 `FULL_DECODE_ONLY` ACLGraph 条件下实测：

| 指标 | 原始基线（512K 纯 HBM） | 1M 纯 HBM | 纯 L2 Host DVA | **双层 L1 HBM + L2 DVA（本项目）** |
|---|---:|---:|---:|---:|
| **KV 总容量** | `793,728 tok` | `1,094,704 tok` (`1.04× 1M`) | `3,339,242 tok` (`3.18× 1M`) | **`3,744,271 tok`（`3.57× 1M`，+4.7×）** |
| **热/冷分层分布** | 全 HBM | 全 HBM | 全 L2 (`2968` 块) | **`L1 HBM 360 块 (~415K)` + `L2 DVA 2968 块 (~3.34M)`** |
| **32K Prefill TTFT** (`~29.6K`) | — | ~5s | `8.36s` | **`5.61s`（较纯 L2 提速 1.49×）** |
| **128K Prefill TTFT** (`~118K`) | — | ~16s | `36.97s` | **`20.40s`（较纯 L2 提速 1.81×）** |
| **128K 单路 Decode** | — | `56.6 tok/s` | `38.3 tok/s` | **`46.6 tok/s`（较纯 L2 提升 +21.7%）** |
| **508K 跨层单路实测** | 不支持 | 占近半显存 | ~170s TTFT | **`TTFT 129.1s`，`Decode 47.4 tok/s`，L1/L2 双针 2/2 命中** |
| **短上下文热态 Decode** | `~63 tok/s` | `63.7 tok/s` | `50.0–53.3 tok/s` | **`51.9–54.8 tok/s`**（`max-num-seqs=32`） |
| **Card 0–1 显存占用** | `~29.6 GiB` | `31.8 GiB` | `25.8 GiB` | **`30.4 GiB`（空载）/ `31.8 GiB`（508K 峰值缓存后）** |
| **Host 内存占用** | `0` | `0` | `74 GiB` HugePages | **`74 GiB` HugePages**（按需可调 `DVA_GB`） |

### 精度与高并发长上下文压力测试
- **单元测试（Card 2）**：L1 HBM 写入/解码、L2 Host DVA 写入/解码、单请求跨 L1+L2 混合解码、零拷贝 L1 Prefill、混合 L1+L2 Flat Prefill 全部 **`max_abs_diff = 0.000000`（100% Bit-Exact）**。
- **单路 `508,327 tokens` 跨层双针测试**：同一请求同时跨越 `L1 HBM[0..359]` 与 `L2 Host DVA[360..441]`，前半段 `112K` 处 L1 密文口令与后半段 `470K` 处 L2 密文口令 **2/2 全部精确召回**；释放后 KV 立即归 `0.00%`，紧随其后的 `32K` 请求立刻回到 L1 HBM 零拷贝满速（`TTFT 6.57s`）。
- **超高并发压测（纯 BF16 零精度损失）**：
  - **`16 路 × 100K`（`1.6M` 总上下文）**：**`16/16` 精确召回**，0 抢占、0 泄漏；
  - **`3 路 × 512K`（`1.5M` 总上下文）**：**`3/3` 精确召回**；
  - **`12 路 × 120K` 同时在线 `1.31M` 活跃 KV**：**`12/12` 精确召回**，聚合 Decode 峰值 **`173.2 tok/s`**。

---

## 支持的 Atlas 800I/T A2 硬件矩阵与推荐参数

配套 Docker 镜像已预编译全部 6 款昇腾 910B SoC（`ascend910b1` / `ascend910b2` / `ascend910b2c` / `ascend910b3` / `ascend910b4` / `ascend910b4-1`）的 AscendC 核函数及纯 C 全芯片通用 MemFabric 垫片，运行时按芯片型号自动匹配；其他芯片（如 Ascend 910_93 / A3 或 `x86_64` 宿主机）会在首次启动时自动调用 `scripts/build_kernels.sh` 编译并缓存。

| 硬件规格 | 权重类型 | 并行 (`TP`) | 推荐 `HBM_BLOCKS` (`auto` 默认值) | 推荐 `DVA_GB` / 卡 | 预估总 KV 容量 | 宿主机 HugePages 需求 |
|---|---|---:|---:|---:|---:|---:|
| **2× 32GB (910B4)** | W4A8 | `2` | `320`（约 `369K` L1；极限可调 `360`≈`415K`） | `36 GiB` | **`~3.70M`（`3.5× 1M`）** | `74 GiB` (`37888 × 2MB`) |
| **4× 32GB (910B4)** | W4A8 | `4` | `720`（约 `829K` L1） | `32 GiB` | **`~3.80M+`** | `130 GiB` |
| **4× 32GB (910B4)** | **官方原版 BF16** | `4` | `0`（纯 L2，彻底打破原版 266K OOM 瓶颈！） | `32 GiB` | **`~3.00M`（`2.8× 1M`）** | `130 GiB` |
| **1× 64GB (910B1/B2/B3)** | W4A8 | `1` | `640`（约 `737K` L1） | `64 GiB` | **`~3.70M`** | `66 GiB` |
| **2× 64GB (910B1/B2/B3)** | W4A8 | `2` | `1800`（约 **`2.07M` 全 HBM 热池**！） | `48 GiB` | **`~6.50M`（`6.2× 1M`）** | `98 GiB` |
| **2× 64GB (910B1/B2/B3)** | **官方原版 BF16** | `2` | `800`（约 `922K` L1） | `48 GiB` | **`~5.30M`（`5.0× 1M`）** | `98 GiB` |

> **注意**：`Qwen4-35B-A3B` 含 `38.19 GiB` PLE 词表常驻宿主机普通内存（`--engram-config '{"cpu_offload":true}'`），因此宿主机总内存建议满足：`可用普通内存 >= 48 GiB + (TP_SIZE × DVA_GB + 2 GiB)`。

---

## 快速开始（3 步启动）

### 方式一：直接拉取国内免墙 CNB 镜像（推荐，`linux/arm64` 鲲鹏开箱即用）

> 若你之前已经拉取过 `v0.34.0rc1-qwen4moe`，本次仅需增量下载 **~1.4 MiB**！
> 镜像摘要（Digest）：`sha256:c6ff3069a7619eb7ab9c99f8e24c33527f71e9e0c33f7cbdd7c498c7443f33d4`（`linux/arm64`）

```bash
# 1. 拉取含全系 910B 预编译核函数的镜像
docker pull docker.cnb.cool/shabbywhineyear/buddhahouse/vllm-ascend:v0.34.0rc1-qwen4moe-dva

# 2. 克隆本脚本仓库（或使用 ModelScope 模型仓内自带脚本）
git clone https://github.com/ShabbyWhineYear/qwen4-ascend-dva-kv.git
cd qwen4-ascend-dva-kv

# 3. 一键启动（以 2×32GB 910B4 跑 W4A8 为例；root 下会自动按需配置 2MB HugePages）
MODEL_DIR=/data/models/Qwen4-35B-A3B-w4a8 \
NPU_DEVICES=0,1 \
PORT=8000 \
DVA_GB=36 \
HBM_BLOCKS=auto \
bash scripts/start_docker.sh
```

若使用 **官方原版 BF16 权重**（例如 4×32GB 或 2×64GB）：
```bash
MODEL_DIR=/data/models/Qwen4-35B-A3B \
NPU_DEVICES=0,1,2,3 \
QUANTIZATION=none \
DVA_GB=32 \
HBM_BLOCKS=auto \
bash scripts/start_docker.sh
```

### 方式二：在已有 `vllm-ascend:v0.34.0rc1` 容器上直接挂载使用（免拉镜像 / 支持 `x86_64`）

```bash
git clone https://github.com/ShabbyWhineYear/qwen4-ascend-dva-kv.git /opt/qsa_dva

# 在容器内编译当前机器 NPU 型号的 AscendC 核函数（约 15 秒）并挂接钩子
bash /opt/qsa_dva/scripts/build_kernels.sh auto
python3 /opt/qsa_dva/scripts/install_hooks.py

# 启动服务（默认仅在 QWEN4_QSA_DVA_OFFLOAD=1 时生效，设为 0 即完全回退原生 vLLM-Ascend）
QWEN4_QSA_DVA_OFFLOAD=1 QWEN4_MODEL_PATH=/models/Qwen4-35B-A3B-w4a8 \
  bash /opt/qsa_dva/scripts/serve_qwen4_dva.sh
```

### 持久化宿主机 HugePages（生产建议）
```bash
# 例：TP=2 × 36 GiB + 2 GiB 余量 = 74 GiB = 37888 个 2MB 大页
echo "vm.nr_hugepages = 37888" | sudo tee /etc/sysctl.d/99-qsa-dva-hugepages.conf
sudo sysctl -p /etc/sysctl.d/99-qsa-dva-hugepages.conf
```

---

## 核心环境变量旋钮

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `QWEN4_QSA_DVA_OFFLOAD` | `1` | 总开关：`1` 启用双层热冷 DVA；`0` 完全退回原生纯 HBM（零侵入） |
| `QWEN4_QSA_DVA_GB` | `36` | 每张 NPU 分配的 L2 Host-DRAM DVA 池大小（GiB）。每 `12 GiB ≈ 1.11M` tokens |
| `QWEN4_QSA_DVA_HBM_BLOCKS` | `auto` | L1 HBM 热 KV 块数（每块 `1,152 tokens` ≈ `12.37 MiB/卡`）。设 `0` 可退回纯 L2 省下更多 HBM；`2×32GB` 实测最高可设 `360`（`~415K` 热池） |
| `QWEN4_QSA_DVA_GDN_BLOCKS` | `384` | 独立的 HBM GDN/PLE 状态池块数上限（`384` 块 ≈ `4.22 GiB/卡`，支持最高 `32` 路并发） |
| `QWEN4_QSA_DVA_KV_MEMORY_BYTES` | `auto` | 显式指定单卡 KV 显存预算（字节），用于跳过有波动的 profiling 峰值估算并保证多卡对齐 |
| `QWEN4_QSA_DVA_SOC` | 自动检测 | 强制指定目标 NPU SoC（如 `ascend910b2`），通常无需手动设置 |

---

## 回归测试与端到端验证

```bash
# 1. 在单张空闲卡上运行 AscendC 核函数 bit-exact 单元测试（约 15 秒）
python3 /opt/qsa_dva/tests/test_hybrid_kernels.py

# 2. 对已上线服务运行 32K/128K 大海捞针 + 510K 单路跨层双针 + 16×100K 并发压测
python3 tests/bench_verify.py --url http://127.0.0.1:8000/v1/chat/completions --model Qwen4-35B-A3B-w4a8 --mode smoke
python3 tests/bench_verify.py --url http://127.0.0.1:8000/v1/chat/completions --model Qwen4-35B-A3B-w4a8 --mode cross510k
python3 tests/bench_verify.py --url http://127.0.0.1:8000/v1/chat/completions --model Qwen4-35B-A3B-w4a8 --mode conc --n-conc 16
```

---

## 相关资源与致谢

- **核心思路来源**：感谢 MiniMax 团队开源 **[MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)**，为超长上下文稀疏冷热分层 KV 卸载提供了极具启发性的系统范式。
- **配套量化权重（ModelScope）**：[ljynhhzw/Qwen4-35B-A3B-w4a8](https://modelscope.cn/models/ljynhhzw/Qwen4-35B-A3B-w4a8)（含全套 6 项 EvalScope 权威客观基准验证，GPQA-Diamond `86.87%` vs 原版 `86.9%`）。
- **基础框架与上游社区**：感谢通义千问团队开源 [Qwen/Qwen4-35B-A3B](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B)，以及 vLLM、vLLM-Ascend 与 MemFabric 社区。
- **许可证**：[Apache License 2.0](./LICENSE)。

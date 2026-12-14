# MNN Lookahead · Android ARM64 真机实测报告

2026-12-14 · Samsung Galaxy S25 Ultra（`SM-S938U1`）· Snapdragon 8 Elite（`SM8750`）· Android 15（API 35）· Qwen3-0.6B-MNN（INT4 权重，`normal.json`）

## 1. 硬件环境与实测范围

- **设备**：Samsung Galaxy S25 Ultra（Firebase Android Device Streaming 云真机，单次会话 15 分钟）
- **CPU 拓扑**：8 核 ARM64 Oryon（`cpu0–5` 最高 `3.53 GHz` + `cpu6–7` 最高 `4.47 GHz`）
- **二进制与模型**：NDK r27d 交叉编译 ARM64 `lookahead_bench`（strip 后 6.2 MiB），7 个文件上机前后均经 SHA-256 逐项校验
- **配置**：`normal.json`（CPU / greedy / `draft=3` / `limit=24` / 关闭 KV 复用），峰值内存（`VmHWM`）约 `2954 MiB`

全部 6 组实验共采集 **436 条推理记录（含预热）**，所有投机路径与同轮 AR **436/436（100%）逐 token ID 严格一致**；且留出集 7 条输入（含预热）的 AR 输出与 x86-64（Ryzen 7 5800H）**7/7 完全一致**，验证了跨架构确定性。

| 数据集 | 线程 | 轮次 | 记录数（含预热） | 一致性 | 原始数据 |
|---|---:|---:|---:|---|---|
| 开发集冷机校验（`check`） | 4 | 1 | 36 | 36/36 exact | [check](results/android-s25u/check/raw.jsonl) |
| 开发集主对照（`main-4t`） | 4 | 3 | 108 | 108/108 exact | [main-4t](results/android-s25u/main-4t/raw.jsonl) |
| 独立留出集（`holdout-4t`） | 4 | 4 | 112 | 112/112 exact | [holdout-4t](results/android-s25u/holdout-4t/raw.jsonl) |
| 开发集线程对比（`dev-1t`） | 1 | 2 | 72 | 72/72 exact | [dev-1t](results/android-s25u/dev-1t/raw.jsonl) |
| 开发集线程对比（`dev-2t`） | 2 | 2 | 72 | 72/72 exact | [dev-2t](results/android-s25u/dev-2t/raw.jsonl) |
| 开发集 8 线程首轮（`dev-8t-trial1`） | 8 | 1* | 36 | 36/36 exact | [dev-8t-trial1](results/android-s25u/dev-8t-trial1/raw.jsonl) |

*\* `dev-8t` 在第 2 轮途中到达 15 分钟默认会话时长断开，此处仅保留完整的 Trial 1（四模式 36 条记录）并通过 `bench/compare.py` 校验。*

## 2. 四线程独立留出集：ARM64 vs x86 跨架构对照

独立留出集（6 条正式输入 × 4 轮 = 每模式 576 tokens，详见 [holdout.tsv](bench/holdout.tsv)）：

| 平台 | 模式 | 总耗时 | 吞吐 | 相对 AR | 批量验证 | 接受 / 候选 | KV 回滚 | 估算 `T_batch / T_single` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| x86 Ryzen 7 5800H (4t) | AR | 55.540 s | 10.4 tok/s | — | 0 | — | 0 | 1.00× |
| x86 Ryzen 7 5800H (4t) | fixed | 41.884 s | 13.8 tok/s | −24.59% | 128 | 212 / 380 (55.8%) | 172 | ~1.25× |
| x86 Ryzen 7 5800H (4t) | adaptive | 41.933 s | 13.7 tok/s | −24.50% | 94 | 152 / 282 (53.9%) | 130 | ~0.81× |
| x86 Ryzen 7 5800H (4t) | feedback | 40.741 s | 14.1 tok/s | −26.64% | 100 | 192 / 300 (64.0%) | 108 | ~1.02× |
| **ARM64 S25 Ultra (4t)** | **AR** | **34.711 s** | **16.6 tok/s** | — | 0 | — | 0 | 1.00× |
| **ARM64 S25 Ultra (4t)** | **fixed** | **25.347 s** | **22.7 tok/s** | **−26.98%** | 128 | 212 / 380 (55.8%) | 172 | **~1.04×** |
| **ARM64 S25 Ultra (4t)** | **adaptive** | **25.853 s** | **22.3 tok/s** | **−25.52%** | 92 | 152 / 276 (55.1%) | 124 | ~0.67× |
| **ARM64 S25 Ultra (4t)** | **feedback** | **26.953 s** | **21.4 tok/s** | **−22.35%** | 100 | 192 / 300 (64.0%) | 108 | **~1.01×** |

在开发集 4 线程 3 轮（[main-4t](results/android-s25u/main-4t/comparison.json)）中，三种投机路径相对 AR 分别为：fixed **−19.30%**（24.26s）、adaptive **−17.80%**（24.71s）、**feedback −21.79%（23.51s，相对 fixed −3.09%）**；在 `explain` 与 `zh` 两个低命中样本上，fixed 分别比 AR 慢 `+24.4%` 与 `+17.6%`，而 feedback 成功消除劣化（`explain`: 1342ms vs AR 1396ms；`zh`: 1127ms vs AR 1103ms）。

## 3. 线程扩展性（1 / 2 / 4 / 8 线程）

在开发集（8 条正式输入，`normal.json`）上的多核扩展表现：

| 线程数（状态） | AR | fixed | adaptive | feedback | fixed vs AR | feedback vs AR | feedback vs fixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1t（2 轮，热机） | 8.7 tok/s (97.1 ms/step) | 13.0 tok/s | 11.4 tok/s | 12.5 tok/s | **−33.54%** | −30.91% | +3.96% |
| 2t（2 轮，热机） | 15.2 tok/s (53.9 ms/step) | 21.4 tok/s | 16.1 tok/s | 17.4 tok/s | **−28.91%** | −12.79% | +22.68% |
| 4t（1 轮，冷机） | 20.8 tok/s (40.3 ms/step) | 29.3 tok/s | 27.6 tok/s | 28.0 tok/s | **−29.03%** | −25.63% | +4.80% |
| 4t（3 轮，升温中） | 19.2 tok/s (42.7 ms/step) | 23.7 tok/s | 23.3 tok/s | **24.5 tok/s** | −19.30% | **−21.79%** | **−3.09%** |
| 8t（1 轮*，热机） | 18.9 tok/s | 22.1 tok/s | 20.0 tok/s | 25.9 tok/s | −14.59% | −27.13% | −14.68% |

1 → 2 → 4 线程吞吐显著提升（AR `8.7 → 15.2 → 20.8 tok/s`），4 → 8 线程未再扩展，符合端侧 LPDDR5X 访存带宽受限与大小/超性能核调度特征。

## 4. 关键工程发现（为什么 ARM64 上“少验证、少回滚”不一定更省时？）

1. **端侧强带宽受限导致验证边际成本极低（Roofline 机制）**：
   - Qwen3-0.6B INT4 权重约 413 MB，decode 阶段被访存带宽主导。在 S25 Ultra 上，4-token 批量验证前向与 1-token 单步前向耗时比仅约 **`α = T_batch / T_single ≈ 1.01×–1.04×`**（x86 上约 `1.25×`）。
   - 投机验证的理论盈亏平衡条件为 **`E[accepted] > α − 1`**。当 `α ≈ 1.04` 时，只要单次批量验证平均能接受超过 `0.04` 个 token 就接近回本；因此固定偏向保守的跳过策略在 1t/2t 和留出集上虽减少了 21.9%–30.9% 验证次数与 37.2%–51.1% 回滚，但因少接受 10–20 个候选而多走 10–20 轮单步前向，总耗时反而不如 `fixed`。
   - **后续改进方向**：门控不应使用跨平台固定阈值，而应基于在线 `EMA(T_batch) / EMA(T_single)` 动态估计当前设备与热态下的 `α`，在低 `α`（带宽受限）时收紧跳过条件，仅拦截近零命中区间（如 `explain`/`zh`）。
2. **移动设备温控与异构核调度的实测证据**：
   - 连续推理 8 分钟后，设备由 **`Thermal Status: 0`**（AP `30.1°C` / SKIN `28.6–30.8°C` / BAT `24.4°C`）进入 **`Thermal Status: 1`**（轻度温控，SKIN 阈值 `36.0°C`；实测 AP `49.9°C` / SKIN `37.8–38.1°C` / BAT `31.6–32.5°C`），完整日志见 [thermals.log](results/android-s25u/thermals.log)。
   - 同为 4 线程，冷机 `check` 的 AR 为 `20.8 tok/s`（`40.3 ms/step`），升温至 `holdout-4t` 后降至 `16.6 tok/s`（`47.7 ms/step`，降幅约 20%）。同时 6×3.53GHz 与 2×4.47GHz 异构调度导致单轮配对波动显著（如 `holdout-4t` 四轮 `feedback vs fixed` 为 `+39.55% / +3.25% / -13.21% / +3.55%`），进一步印证端侧基准必须记录热态并采用多轮轮换配对。
3. **内存瓶颈与 `normal` vs `block` 权衡**：
   - `normal.json` 在手机上峰值常驻内存达 `2954 MiB`（接近 3 GB），在 8GB 端侧设备上偏高；生产环境更倾向低内存配置，但低内存路径在 x86 上已复现前向分组引发的 greedy top-1 翻转，ARM64 下的 `block.json` 行为与长序列（`limit=64`）留待剩余 15 分钟云真机额度补充验证。

## 5. 复现校验命令

本地无需连接手机即可从原始记录重算全部结果并核对 token 一致性：

```bash
for d in check main-4t holdout-4t dev-1t dev-2t dev-8t-trial1; do
  python3 bench/compare.py "results/android-s25u/$d"
done
```

# MNN-Lookahead

基于阿里 **[MNN](https://github.com/alibaba/MNN)**（3.6.2）C++ Runtime 的端侧大模型 Lookahead 投机解码正确性修复、自适应回退策略与跨平台（x86-64 / Android ARM64 真机）实测验证。

> **上游 PR**：Lookahead 核心正确性修复已拆分为最小纯 Bugfix 提交至上游 **[alibaba/MNN#5322](https://github.com/alibaba/MNN/pull/5322)**。  
> **技术报告**：[WSL2 x86 交付报告](DELIVERY.md) · [Galaxy S25 Ultra ARM64 真机报告](ANDROID_REPORT.md) · [WSL 构建说明](WSL.md)

---

## 核心工作

### 1. MNN C++ Runtime Lookahead 正确性修复
改动集中在 [runtime/lookahead.cpp](runtime/lookahead.cpp) 与 [runtime/ngram.hpp](runtime/ngram.hpp)，不破坏共享的 MTP / Eagle / DFlash 路径：

- **严格遵守 `max_new_tokens` 预算**：将预算校验前移到图宽度选择与逐项提交阶段，修复 `max_new_tokens = 1` 等边界下整块超发 token 的越界问题（独立复现见 [tests/upstream.py](tests/upstream.py)）。
- **统一流式输出、正文与上下文锁保护**：所有当前 token、接受草稿与停止符均通过单一 `emit` 路径在 `mContext->mutex` 内同步更新 `history_tokens` / `output_tokens` / `generate_str`，释放锁后再刷新 `*mContext->os`。
- **修复分段续写丢 EOS 与 `chunk_limits` 补齐取错行**：预算耗尽时保留未采样的 `validLogitStart / validLogitSize`，不提前覆盖 `current_token`；入口与验证取行统一按有效末行索引。
- **拆分真实草稿长度与图补齐位**：取消 `ngram_cache_search` 内部补 `0`，区分真实候选宽度 `valid` 与执行宽度 `sent`，杜绝模型预测出 token ID `0` 时误接受补齐槽，并精确设置 `mMeta->remove = sent - committed`。
- **`ngram.hpp` 越界与拷贝修复**：将 `mNgramKeyMaxLen` 钳位至 `[1, 8]` 防止栈写越界，改用 `const std::vector<int>&` 消除每步全量历史拷贝，并在提交后再增量更新 n-gram 缓存。

### 2. 自适应与单步反馈回退策略（实验特性，默认关闭）
实现于 [runtime/lookahead_gate.hpp](runtime/lookahead_gate.hpp)（请求内 64 槽固定表，零额外模型前向）：
- 按 n-gram 匹配长度分桶，结合连续全错与单位时间成本自动退避；
- 在短匹配被跳过时复用单步解码得到的真实下一 token 更新命中反馈，兼顾低命中止损与规律序列（如 `count`/`sequence`）的命中恢复。

### 3. 四模式差分基准、前缀重放与低内存分歧诊断
- [bench/measure.py](bench/measure.py) 与 [bench/compare.py](bench/compare.py)：轮换 `ar / fixed / adaptive / feedback` 四模式，保留原始 token ID；任一预热或正式请求不一致即拒绝输出加速比。
- [tests/context.cpp](tests/context.cpp)（36 项回归）：覆盖流式/非流式、`generate(1)` 单步续写、首位/块内/跨边界停止符、`chunk_limits` 补齐与 `reset()`。
- [tests/replay.cpp](tests/replay.cpp)：固定相同前缀与 token ID，定位低内存配置（`block.json`）下仅改变前向分组即可触发 greedy top-1 翻转的数值敏感性。

---

## 跨平台实测结果（Qwen3-0.6B-MNN INT4，Greedy CPU）

### 独立留出集（6 条正式输入 × 4 轮 = 576 tokens，`normal.json`，4 线程）

| 平台 | 模式 | 总耗时 | 吞吐 | 相对 AR | 批量验证 | 接受 / 候选 | KV 回滚 | 估算 `T_batch / T_single` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| WSL2 x86 Ryzen 7 5800H (4t) | AR | 55.540 s | 10.4 tok/s | — | 0 | — | 0 | 1.00× |
| WSL2 x86 Ryzen 7 5800H (4t) | fixed | 41.884 s | 13.8 tok/s | −24.59% | 128 | 212 / 380 (55.8%) | 172 | ~1.25× |
| WSL2 x86 Ryzen 7 5800H (4t) | feedback | 40.741 s | 14.1 tok/s | −26.64% | 100 | 192 / 300 (64.0%) | 108 | ~1.02× |
| **Android Galaxy S25 Ultra (SM8750, 4t)** | **AR** | **34.711 s** | **16.6 tok/s** | — | 0 | — | 0 | 1.00× |
| **Android Galaxy S25 Ultra (SM8750, 4t)** | **fixed** | **25.347 s** | **22.7 tok/s** | **−26.98%** | 128 | 212 / 380 (55.8%) | 172 | **~1.04×** |
| **Android Galaxy S25 Ultra (SM8750, 4t)** | **feedback** | **26.953 s** | **21.4 tok/s** | **−22.35%** | 100 | 192 / 300 (64.0%) | 108 | **~1.01×** |

### S25 Ultra 线程扩展性（开发集 `prompts.tsv`，`normal.json`）

| 线程数（状态） | AR | fixed | feedback | fixed vs AR | feedback vs AR | 一致性（含预热） |
|---|---:|---:|---:|---:|---:|---|
| 1t（2 轮，热机） | 8.7 tok/s | 13.0 tok/s | 12.5 tok/s | **−33.54%** | −30.91% | 72/72 exact |
| 2t（2 轮，热机） | 15.2 tok/s | 21.4 tok/s | 17.4 tok/s | **−28.91%** | −12.79% | 72/72 exact |
| 4t（1 轮，冷机） | 20.8 tok/s | 29.3 tok/s | 28.0 tok/s | **−29.03%** | −25.63% | 36/36 exact |
| 4t（3 轮，升温中） | 19.2 tok/s | 23.7 tok/s | **24.5 tok/s** | −19.30% | **−21.79%** | 108/108 exact |
| 8t（首轮，热机） | 18.9 tok/s | 22.1 tok/s | 25.9 tok/s | −14.59% | −27.13% | 36/36 exact |

**关键工程结论**：
1. **跨架构完全一致**：S25 Ultra 全部 **436/436** 条实测记录与 AR 逐 token 一致，且留出集 7/7 条输入与 x86-64 逐 token 相同。
2. **Roofline 机制解释为何端侧减少回滚未必降耗**：在 SM8750 上 413 MB INT4 权重访存主导 decode，实测 4-token 批量验证相对单步仅约 **`α = T_batch / T_single ≈ 1.01×–1.04×`**（x86 上约 `1.25×`），理论盈亏点 `E[accepted] > α − 1` 极低；固定阈值门控虽减少了 21.9%–30.9% 验证与 37.2%–51.1% 回滚，但跳过边界候选带来的额外单步轮数抵消了省下的验证开销（但在 `explain`/`zh` 等近零命中样本上成功消除了 fixed 的 `+17%–24%` 劣化）。因此保持实验门控默认关闭，后续方向为在线 `EMA(T_batch) / EMA(T_single)` 动态阈值。
3. **真实温控降频**：连续推理 8 分钟后，设备由 `Thermal Status: 0`（SKIN `30.8°C`）进入 `Thermal Status: 1`（SKIN `38.1°C` / AP `49.9°C`），4 线程 AR 从 `20.8 tok/s` 降至 `16.6 tok/s`（约 20% 降频）。

---

## 目录结构

```text
runtime/              # 修改后的 MNN Lookahead C++ 源码 (lookahead.cpp, ngram.hpp, lookahead_gate.hpp)
bench/                # C++ 基准入口、四模式测量驱动、严格一致性汇总脚本与测试集
scripts/              # Linux/WSL 与 Android NDK ARM64 构建、部署和模型校验脚本
tests/                # 门控/ngram 单测、36 项上下文状态回归、预算测试、前缀重放与上游复现
results/
  wsl-v3/             # x86-64 完整归档（holdout, normal, block, replay, context, upstream）
  android-s25u/       # Galaxy S25 Ultra (SM8750) 1/2/4/8 线程归档与温控日志
```

---

## 快速验证与复现

### 1. 无需模型：离线复核全部实测数据与单元测试
```bash
# 运行离线策略与测量脚本测试
python3 scripts/wsl.py test
python3 tests/measurement.py
python3 tests/android_deploy.py

# 从原始 JSONL 逐条重算 token 一致性与耗时对比
python3 bench/compare.py results/wsl-v3/holdout
python3 bench/compare.py results/android-s25u/holdout-4t
python3 bench/compare.py results/android-s25u/main-4t
```

### 2. 完整编译与实测（Linux / WSL2）
模型使用 [taobao-mnn/Qwen3-0.6B-MNN](https://huggingface.co/taobao-mnn/Qwen3-0.6B-MNN/tree/87d3a7dacb6816d300b537db4a6de757acf9cb53)（SHA-256 清单见 [scripts/model.py](scripts/model.py)），拉取并构建 MNN 3.6.2（`052fca7`）：

```bash
python3 scripts/wsl.py build -j 4
python3 tests/upstream.py
python3 tests/budget.py build/lookahead_bench model/config.json
python3 tests/context.py
python3 scripts/wsl.py bench --profile normal --reps 1 --feedback
```

Android ARM64 交叉编译与 ADB 真机部署：
```bash
python3 scripts/build.py --ndk /path/to/android-ndk-r27d -j 4
python3 scripts/android.py --normal --threads 4 --reps 3 --feedback --out runs/android-run
```

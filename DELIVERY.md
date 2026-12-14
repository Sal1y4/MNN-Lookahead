# MNN Lookahead · WSL CPU 交付报告

2026-12-14 · MNN 3.6.2，提交 `052fca7` · Qwen3-0.6B-MNN · CPU greedy

**验收结果**　normal 留出集的 84 次投机请求均与同轮 AR 一致，含 12 次预热。feedback 对比 fixed 少执行 28 次批量验证，少回滚 64 个 KV 位置。四轮耗时变化方向不一，未将实验策略设为默认。低内存配置仍有分歧，详见末节。

- [原版对照](results/wsl-v3/upstream.txt)　使用同一 code 提示，预算 1，未修改的上游输出 4 项，修复版输出 1 项。原版日志中 fixed 表示命令行选择 Lookahead，实际链接的是上游代码。
- [预算测试](results/wsl-v3/budget.txt)　四模式各测 1、3、4、5、7，20 次全部通过。
- [状态测试](results/wsl-v3/context.txt)　四种模式共 36 项检查通过，覆盖正文、无流、逐次单步、补齐、受控停止和重置。停止符只写入临时 tokenizer 副本。另有门控、增量索引及测量脚本单测。
- [留出集实测](#独立输入结果) · [原始数据](results/wsl-v3/holdout/raw.jsonl) · [源码](runtime/lookahead.cpp)

## 解决了哪些问题

上游 Lookahead 在循环开头判断生成上限，一轮可以向外发送多个 token。预算只剩一个位置时，整批接受会越界。仅在返回前截断 ID 无法撤回流式输出，也无法同步恢复已经前进的历史和 KV。基于原有的固定宽度验证图与单步图，本项目在预算不足时走单步，在验证时只提交真实候选的连续正确前缀。

前期排查定位了预算边界、流式正文同步、续写 EOS 与输入补齐取行四类缺陷。[当前生成循环](runtime/lookahead.cpp) 将采样、验证、提交以及预算边界放在 Lookahead 内处理，保持共享的 MTP、Eagle 和 DFlash 代码不变。

| 失败现场 | 修改 | 为什么这样做 |
|---|---|---|
| code 的输出流 96 字节，generate_str 只有 26 字节 | 当前项和已接受项使用同一个 emit，历史、ID、正文由同一把锁保护，释放锁后再写外部流 | 避免只修流式路径或重复发送。无流时也保留正文 |
| 第 5 项是停止符时，一次生成 5 与 4+1 的结果不同 | 最后一项恰好耗尽预算时保存有效 logits 的位置和宽度，下次调用再采样 | 保留最后一个已提交 token，避免公共入口将尚未提交的停止符当成已处理。无需修改 Llm 的全局状态机 |
| 33 个输入补齐到 64 后首 token 读错行 | 首次与续写采样均传入 validLogitStart/Size，验证时从有效末行反推行号 | 与 AR 使用相同有效区间，区分模型的输入补齐和草稿补齐 |
| 草稿补齐为合法的 ID 0 | 分离真实宽度 valid、执行宽度 sent、提交量 committed | 补齐位只用于图执行，删除量为 sent−committed，真实 ID 0 仍可正常接受 |
| n-gram 键长配置越界、增量索引读取旧尾部 | 键长限制到 1–8，历史提交后再更新。预算不够整块时不建表 | 控制数组边界，单步续写避免每步重建整个索引 |

只有经过前向的非停止项计入 all_seq_len。停止 ID 计入 output_tokens、history_tokens、gen_seq_len，流只发结束标记。KVMeta::remove 在下次前向执行，不能要求所有时刻 getCurrentHistory() 都等于逻辑长度。例子中 prompt 长度为 33，宽 4 验证在第 3 项停止。此时逻辑长度应为 35，物理计数暂为 37，下一次前向要处理余下的 2 行。

## 可关闭的候选策略

固定同一个可执行文件，以 AR 衡量整个投机路径，以 fixed 衡量门控的增量价值。原版只用于复现正确性缺陷。

| 模式 | 决策 |
|---|---|
| ar | 普通单步解码 |
| fixed | 有真实候选且预算容得下验证块时就验证，包含共用修复 |
| adaptive | V2。拒绝所有一元匹配，其余按长度 2 和 ≥3 分桶，结合两次全错、单位成本和单步移动平均暂时退避 |
| feedback | V3 实验。保留长匹配退避。短匹配按首候选 ID 记录最近一次预测是否正确，首次单步观察，再次出现时参考反馈 |

[门控实现](runtime/lookahead_gate.hpp) 使用 64 个固定槽，保留完整 token 标签。碰撞按未命中处理，状态只存在于一次 generate 内。即使批量验证被拒绝，单步也能提供下一 token，因此不增加额外模型前向。不同上下文可能预测同一 ID，最近一次命中也不保证下一次有收益。

开发集 count 说明了该取舍。normal 单轮中，fixed、adaptive、feedback 分别接受 8、1、6 个真实候选，对应请求耗时 1682、2105、2456 ms。新策略恢复了部分命中，但这个样本没有变快。该输入参与了策略设计，不作为独立验证。

## 复现约定

WSL2 x86-64，Ryzen 7 5800H，GCC 11.4，Release 静态库，四线程。使用 taskset 将基准进程限制在 2、4、6、8 四个逻辑 CPU。WSL 不保证独占宿主核心。先前五个模型文件的 SHA-256 清单见 [scripts/model.py](scripts/model.py)。run.json 记录输入配置文件，实际 C++ 基准在加载前覆盖为 CPU、greedy、关闭 KV 复用与动态 n-gram 更新。每个模式单独启动，先预热，原始文本续写，草稿长度 3，最多生成 24 项。每轮轮换顺序，预热计入正确性，剔除其计时。wall 从分词后到 response 返回，包含 prefill 和流输出，不含加载、分词和事后校验。

在 WSL 主仓运行，模型与依赖准备见 [README](README.md)。不同 worktree 串行执行基准。

```bash
python3 scripts/wsl.py test
python3 scripts/wsl.py build -j 4
python3 tests/measurement.py
python3 tests/upstream.py
python3 tests/budget.py build/lookahead_bench model/config.json
python3 tests/context.py
python3 tests/context.py --replay
taskset -c 2,4,6,8 python3 scripts/wsl.py bench --profile normal --reps 1 --feedback
mkdir -p runs
out=$(mktemp -d runs/validation-XXXXXXXX)
taskset -c 2,4,6,8 python3 bench/measure.py --config model/normal.json --prompts bench/holdout.tsv --reps 4 --feedback --out "$out/holdout"
python3 bench/compare.py "$out/holdout"
taskset -c 2,4,6,8 python3 scripts/wsl.py bench --profile block --reps 1 --feedback
```

最后一条为低内存诊断。发现 ID 分歧会返回 2，保留原始记录。summary.csv 的耗时用于逐例排查，含失败样本。正式比较使用 [compare.py](bench/compare.py)，重新配对原始 ID，任一预热或正式输入失败就拒绝输出加速比。trace 包含主机端统计开销。未验证随机采样、长会话 KV 复用、故障注入、手机温度或能耗。

## 独立输入结果

[六条预先固定的续写输入](bench/holdout.tsv) 包含日志复制、C++ 补全、JSON 编辑、数列、中文解释与英文开放生成。normal 下各运行 4 轮，每模式 24 条正式请求，生成 576 项。三种投机模式共 72 条正式请求与 12 条预热，逐项 ID 与同轮 AR 相同，正文、流和长度检查通过。重复轮次用于观察耗时波动，只有 6 个不同的正式输入。该样本未覆盖移动设备的完整工作负载。

| 模式 | 正式请求总耗时 | 解码前向轮数 | 批量验证 | 真实接受 / 候选 | KV 回滚位置 |
|---|---:|---:|---:|---:|---:|
| AR | 55.540 s | 576 | 0 | — | 0 |
| fixed | 41.884 s | 364 | 128 | 212 / 380 | 172 |
| adaptive | 41.933 s | 424 | 94 | 152 / 282 | 130 |
| feedback | 40.741 s | 384 | 100 | 192 / 300 | 108 |

- **全路径**　feedback 相对 AR 的总请求耗时减少 26.64%，包含了 MNN 原有 Lookahead 的贡献。fixed 相对 AR 已减少 24.59%。
- **门控增量**　feedback 相对 fixed 批量验证减少 21.88%，回滚位置减少 37.21%，真实候选接受率从 55.79% 升到 64.00%。同时少接受 20 个 token，多执行 20 轮前向。总耗时下降 2.73%，逐轮变化为 −5.85%、+5.46%、−15.40%、+7.62%。正负各两轮，缺少稳定收益证据。回滚位置是逻辑计数，不能换算成同等比例的带宽或内存节省。
- **与旧门控对比**　feedback 的接受数从 152 恢复到 192，解码轮数由 424 降到 384。sequence 的接受数中位数从 1 恢复到 9。zh_help 两种门控都没有触发批量前向，feedback 的耗时中位数 2227 ms，高于 AR 的 2017 ms。
- **反例与选择**　[开发集 normal](results/wsl-v3/normal/comparison.json) 的 8 条正式输入只有 1 轮，feedback 比 fixed 慢 4.09%。[低内存 block](results/wsl-v3/block/comparison.json) 的 fixed 在 explain[15] 分歧，adaptive 和 feedback 在 warmup[23] 分歧。保持策略默认关闭，需要严格一致性且未验证的配置建议使用 AR。

直接运行 `python3 bench/compare.py results/wsl-v3/holdout` 可从 [原始 ID 和计时](results/wsl-v3/holdout/raw.jsonl) 重算全表。另有 [构建相关文件哈希及输入配置](results/wsl-v3/holdout/run.json) 和 [逐轮配对](results/wsl-v3/holdout/comparison.json)。低内存失败用例使用 `python3 bench/compare.py results/wsl-v3/block` 查看。

## 为什么 greedy 仍然会分歧

[强制前缀重放](tests/replay.cpp) 使用 warmup 在 block 下的前 23 个 AR 输出 ID，绕过候选选择，固定 prompt 与送入模型的有效前缀。对最后 4 个输入改变分组。下表给出预测第 24 项时的前两名和 logits 间距，原始记录见 [replay.txt](results/wsl-v3/replay.txt)。

| 执行方式 | block 第一 / 第二 | block 间距 | normal 第一 |
|---|---|---:|---:|
| 1+1+1+1 | 1414 / 2776 | 0.06542 | 2776 |
| 一次送 4 个真实项 | 1414 / 2776 | 0.04510 | 2776 |
| 2+1+1，不回滚 | 2776 / 1414 | 0.02411 | 2776 |
| 先送 4 项，回滚末 2 项后逐个前向 | 2776 / 1414 | 0.01573 | 2776 |
| 同上，将待回滚的两项替换为零 | 2776 / 1414 | 0.01573 | 2776 |

每条路径都检查了最终 KV 计数与逻辑长度。2+1+1 使用按需克隆的宽 2 模块，仅为诊断。block 下即使没有回滚，分组变化也足以触发本例的排序翻转。normal 下五条路径首选相同。在验证块第 1 行、还没执行回滚时，宽 4 与单步的最大绝对 logits 差在 block 为 0.23166，在 normal 约为 0.000035。这个实验说明计算路径具有数值敏感性，不能单独锁定量化内核，也不能证明其他样例没有 KV 问题。重放采用公开 forward 和 eraseHistory 接口，不是逐层 KV 一致性证明。

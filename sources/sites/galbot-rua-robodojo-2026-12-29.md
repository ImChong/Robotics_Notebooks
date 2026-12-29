# Galbot-RUA：RoboDojo 官方榜单与公开回放核对

- **类型：** 官方评测条目与回放清单；非 Galbot-RUA 方法论文
- **榜单：** <https://robodojo-benchmark.com/leaderboard?bench=sim>
- **条目回放：** <https://robodojo-benchmark.com/leaderboard/rollouts/Galbot_RUA?bench=sim>
- **规则：** <https://robodojo-benchmark.com/leaderboard/agent-rule>
- **完整规则归档：** [2026-12-29 原文核对](robodojo-agent-track-rule-2026-12-29.md)
- **发布/更新：** 2026-12-27 上榜；榜单快照 2026-12-28，核对日 2026-12-29
- **机构：** 银河通用（Galbot）
- **核对范围：** 官方榜单 SPA HTML、公开入口 JS 中完整仿真模型列表、模型类型、审计标星、等权聚合和排序函数、公告、Galbot 专属回放路由及整份公开回放 manifest 中该条目的全部 46 组。与本库此前完整九节规则归档的 JS SHA256 一致。未取得银河通用自身 Galbot-RUA 方法原文/技术报告、Streaming 实验原始表或可执行实现；未播放全部视频或复跑。
- **通读：** 未完成

## 官方榜单复核

公开 JS `/assets/index-DuaZS3kW.js` SHA256 `0037bc23554655029e26fa73bb3da94d8be661171fd4433474f35816f6b6760d`。由 `Yo` 提取模型指标、`ln` 识别 Agent 类型、`Go` 审计对象/`Ee` 判星，按 `bn` 四维均值及 `pa` 排序复算。官方显示 GPT-6.3 Astra；未披露模型具体推理参数、完整 harness、评测日志或代码。

| 四维 | Score | SR |
|---|---:|---:|
| Generalization | 95.45 | 93.83% |
| Precision | 97.70 | 97.50% |
| Long-Horizon | 94.58 | 92.25% |
| Memory | 99.17 | 99.00% |
| Avg. (w/o Open) | 96.73 | 95.65% |

Generalization 标准/随机分别为 95.27/93.33% 与 95.63/94.33%；四维 Score 原始平均 96.725、SR 95.645，按官网舍入显示为 96.73/95.65%。JS 静态 average Score 96.72，与展示计算的 96.73 不同；应以现行聚合为准。

Separate（不混入标星条目）默认 Score 排序：Galbot-RUA 第一，HERON-WorldRUA 第二（85.87/82.81%），差 10.86 分、12.84 个百分点；KnowinAgent-Uni Lite 第三（85.45/83.69%）。按 SR 重排时 KnowinAgent-Uni Lite 第二，差 11.96 个百分点。四项维度的 SR 在 Separate 中均第一。Mixed 混排中 HexaShell*（89.80/87.52%）第二，差 6.93 分、8.13 个百分点；其 Memory 99.33% 高于 Galbot-RUA 的 99.00%，不能把四维第一无条件推广到混排。未标星不等于独立认证或提交材料完全公开。

## 官方公开回放目录

公开 JSON <https://robodojo-benchmark.com/data/rolloutManifest.generated.json>（generatedAt 2026-12-28T12:55:54.909Z，SHA256 `e459d3d416bb5ed6a2252f6d6003b0aab1c163df5669f27c27ebe26288227d0e`）中 `sim.Galbot_RUA` 共 46 组，每组 6 段、共 276 个唯一视频键；去掉 `_random` 后 34 个任务名、12 个随机变体，机器人均为 ARX-X5。文件名记录 joint action、no-checkpoint，但不能据此确定完整模型 I/O 或训练方式。259 success、17 fail 标签，直接按展示片段计算约 93.84%，与榜单的 95.65% 不同；回放目录是展示样本，不是完整试验总体，不能替代四维平均。真机 manifest 未发现 Galbot 对应条目。

## 尚待原文核实（仅线索）

用户提供的发布摘要以及 [媒体转述](https://news.t0001.com/newsflash/202612/1488982.html) 提及 Streaming 中位耗时 1050.8→377.0 秒（算术比 2.7873），成功率 90.8%，交互轮次中位数 40→22.5，RoboColiseum II 本地 59.33 分。尚无团队原始实验表、执行时钟细节、样本数与复现日志可核验；不将这些数字写作官方 RoboDojo 榜单或真机成绩，也不认定已超过 GPT-Ada 的同协议成绩。RoboColiseum/ GPT-Ada 参考：[OpenAI Voyager 发布原文（Robotics）](https://openai.com/index/voyager/)；本次未确认 Galbot 正式提交。

已查团队官网、搜索 arXiv/GitHub/Hugging Face 原始材料及榜单回放，未定位本项目独立论文、开源代码、权重、公开提示词/运行入口或可确认的公司技术报告。此前 [Galbot Astra 策略评测](../../wiki/entities/paper-galbot-astra-embodied-policies.md) 为不同研究，不借用其代码作为本次实现。

映射：[Galbot-RUA](../../wiki/entities/galbot-rua.md)。

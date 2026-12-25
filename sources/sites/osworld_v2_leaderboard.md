# OSWorld 2.0 官方榜单（2026-12-25 快照）

- **榜单：** [官方项目主页](https://osworld-v2.xlang.ai/#leaderboard)
- **公开数据：** [official-results.json](https://osworld-v2.xlang.ai/static/data/leaderboard/official-results.json)；页面 leaderboard.js 实际请求该 JSON。
- **通读：** 已完成
- **阅读边界：** 核读官方主页内容和榜单数据结构，实际取得 58 个记录，updatedAt=2026-12-23；筛选 releaseVersion=v2.1、datasetScope=full、stepBudget=500，共 10 行。默认 all release 不能直接比较不同版本
- **入库日期：** 2026-12-25

| 系统 / 配置 | Binary % | Partial % | 提交口径 |
|---|---:|---:|---|
| openJiuwen CUA Memory + DeepSeek V4.1 Flash 1214 | 47.22 | 78.29 | self-reported，108 题，1 run，GUI+terminal，仅截图 |
| NVIDIA NOCA + Claude Opus 5.5 | 44.44 | 83.00 | self-reported，108 题，1 run，截图+可达性树、GUI+terminal，代码 d995367 |
| Claude Opus 5 max | 44.33 | 77.67 | official=true，batch tool；107919 输出 token/题 |
| Sai + Claude Opus 5 max | 41.67 | 79.38 | 108 题第三方系统提交 |
| MuseSpark 1.3 max | 39.25 | 69.56 | official=true；batch tool，链接的轨迹压缩包名标 106 tasks |

仅为对应筛选下的网页数据快照，并非完整评测轨迹重新运行。official=true 是榜单字段；self-reported 仍由提交方报告。模型、agent harness、观察与执行工具和预算不完全相同；勿把此表与论文 v2026.06.24 或 OSWorld-Verified 混排。

对应 [OSWorld 2.0 / 2.1](../../wiki/entities/paper-osworld-v2.md)。

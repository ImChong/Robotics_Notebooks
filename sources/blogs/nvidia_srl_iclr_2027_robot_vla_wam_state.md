# ICLR 2027 机器人 VLA/WAM 研究现状 | State of Robot VLA/WAM Research at ICLR 2027

- **类型：** 研究博客，含作者原始检索、统计与方法附录；不是 ICLR 官方统计或录用报告。
- **作者：** Moritz Reuss（英伟达西雅图机器人实验室，NVIDIA Seattle Robotics Lab）
- **原始链接：** <https://research.nvidia.com/labs/srl/projects/vla-iclr-2027/>
- **发表日期：** 2026-12（原页仅标月）
- **入库日期：** 2026-12-10
- **核对范围：** NVIDIA SRL 完整官方 HTML，含五部分正文、图表说明、展开的案例和方法附录（检索窗口、筛选、基准使用、公开数据、算力及区域模型口径）。核查该文章自身统计与论证，不是逐篇重审其中引用的论文。
- **通读：** 已完成
- **公开材料：** 官网页可直接读，含图表、检索条件和统计表；未见该调查独立发布的统计脚本或可复跑的完整逐篇标注集。不把被引项目的代码当成本文源码。

## 核心摘录（改写）

| 原文位置 | 可复核信息 | 口径 |
|---|---|---|
| [Part 1](https://research.nvidia.com/labs/srl/projects/vla-iclr-2027/#part-1-robot-foundation-model-rfm-research-by-the-numbers) | 从 42,699 条 ICLR 2027 记录中筛得 1,162 篇机器人相关投稿；滚动 12 个月 arXiv VLA 摘要匹配 2,026 篇 | 2026 年 9 月 30 日 OpenReview 快照；投稿不是录用；上一年窄检索 164 篇，回筛为 193 篇，不能把 6–7 倍当严格同比 |
| [数据盘点](https://research.nvidia.com/labs/srl/projects/vla-iclr-2027/#how-i-counted-the-open-data) | 约 202,000 h：自我中心人类视频 140,400 h，UMI 9,200 h，真机交互 14,800 h，仿真 37,400 h | 公开发布窗口 2025-10-01 至 2026-11-23，多数类型最低 100 h，UMI 最低 50 h；约 88% 人类视频时长没有手姿或动作标签；时长不是有效机器人动作监督量 |
| [Part 2](https://research.nvidia.com/labs/srl/projects/vla-iclr-2027/#benchmark-use-at-iclr-2026-vs-2027) | 562/1,162 报告标准 LIBERO；51/1,162 报告 MolmoSpaces、RoboLab 或 RoboDojo 至少一个 | 同篇可命中多个基准；报告使用可能含离线预测/定位，不等同统一闭环评测；51 是并集而非 25+18+9 的简单相加 |
| [Part 3](https://research.nvidia.com/labs/srl/projects/vla-iclr-2027/#part-3-the-research-trends-one-by-one) | 投稿 WAM/视频预测匹配 249，记忆 87，VLA 强化学习 132，数据质量 6 | 分类非互斥，不是贡献级标注；训练未来预测、推理省去视频生成是常见设计，并非所有 WAM |
| [Part 4](https://research.nvidia.com/labs/srl/projects/vla-iclr-2027/#part-4-frontier-llms-and-agentic-robotics) | 对照纯策略、语言模型叠加低层策略、工具式 harness 和直接动作生成；要求同时报实际耗时与仿真时间，统一观察和适配预算 | RoboDojo 数字早于 12 月验证更新。数据是作者记载的榜单快照，不是当日榜单或统一重跑 |
| [Part 5](https://research.nvidia.com/labs/srl/projects/vla-iclr-2027/#part-5-open-weights-robotics-first-models-and-what-comes-next) | 统计符合约 1,000 h 门槛的 32 个开放权重模型族（29 个确认，3 个按说明推定），其中 21 个中国、6 个美国；另讨论从物理交互数据起训的机器人优先模型 | 2026-10-22 的权重盘点，每族计一次；可下载权重不等于代码、训练数据或许可证开放；阈值及边界案例见附录 |

**对 wiki 的映射：** [ICLR 2027 VLA/WAM 研究现状与评测选型](../../wiki/overview/iclr-2027-robot-vla-wam-state.md)。原文结论含作者个人判断与 ICLR 2028 预测，均不视为已观察到的结果。

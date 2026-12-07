# Sage-Interaction, an Omni Interaction Model with Agentic Task Delegation

- **作者：** Luxin Xu、Zhiqiu Zhang、Song Dai、Futing Wang、Yingpeng Ma、Yun Luo、Yansong Shi、Haodi Lei、Changlian Ma、Yuhan Zhu、Xuyang Hu、Yang Yang、Qi Zhang、Yafu Li、Tong Zhu、Limin Wang、Yu Cheng。
- **团队：** Sage-Interaction Team，上海人工智能实验室。
- **原文：** [arXiv 2612.02084v1](https://arxiv.org/abs/2612.02084v1) · [HTML](https://arxiv.org/html/2612.02084v1) · [PDF](https://arxiv.org/pdf/2612.02084v1)，2026-12-01 提交。PDF 封面副标题强调开源双工交互与异步委派，和 arXiv 条目是同一篇。
- **查阅日期：** 2026-12-07。
- **通读：** 已完成
- **核对范围：** v1 17 页，重点交叉核对数据来源、训练目标、系统事件边界、表 2、图 4–5 和论文限制。

| 证据位置 | 内容 |
|---|---|
| §3、表 1 | 从生活与科学任务场景构造多角色对话轨迹，结合现有音视频任务；采样实例不等于独立真实用户日志 |
| §4、图 2 | MiniCPM-o 4.5 上增加委派动作；冻结音视频编码器，区分稠密语音决策与稀疏主动视频目标 |
| §5、图 3 | 前台持续听说，长任务转后台异步执行；返回结果以工具事件回填到当前会话 |
| §6、表 2、图 4 | FD-Bench 两个版本的不同指标、Daily Delegation 与 Time Speak 的各自评测口径 |
| 图 5、§8 | 七项视频评测中四项领先该表对照；延迟仍在秒级，不是机器人低层实时控制验证 |

对应：[Sage-Interaction 知识详情](../../wiki/entities/paper-sage-interaction.md)。

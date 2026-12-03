# RobotMover：从人类示范中学习移动大件物体｜RobotMover: Learning to Move Large Objects From Human Demonstrations

- **原文：** [arXiv:2502.05271v2](https://arxiv.org/abs/2502.05271v2) · [PDF](https://arxiv.org/pdf/2502.05271v2) · [HTML](https://arxiv.org/html/2502.05271v2)
- **期刊：** IEEE Transactions on Robotics, 42, 3590–3605 (2026)，[DOI](https://doi.org/10.1109/TRO.2026.3723958)；出版者登记记录中 Jimmy Yang 署名为 Tsung-Yen Yang。
- **作者 / 机构：** Tianyu Li、Joanne Truong、Jimmy Yang、Alexander Clegg、Akshara Rai、Sehoon Ha、Xavier Puig；佐治亚理工学院与 Meta FAIR。
- **版本：** arXiv v2（2025-05-14）；v1 及作者项目页使用旧题名 *Learning to Move Large Objects by Imitating the Dynamic Chain*，不是另一篇论文。
- **项目主页：** [作者主页归档](../sites/robotmover.md)。
- **核对范围：** v2 的 15 页 PDF（正文 §§I–VIII、图 1–12、附录 IX-A–C、算法 1），期刊元数据；技术和指标按公开 v2 记载，不假定期刊版逐字相同。
- **通读：** 已完成

| 锚点 | 核对摘要 |
|---|---|
| §IV、图 3–5 | 在人/机与物体之间用少量节点形成共享交互描述；模仿奖励同时对齐物体状态和链段，并由接触门控。 |
| §§V–VI、图 6–9 | Genesis 简化接口训练的 20 Hz 策略零微调到 Spot；仿真全动力学条件采用不同动作接口。真机物体速度是接触后的稳定移动指标，不是机器人无负载速度。 |
| §§VI-E–VII、附录 IX | 搬运由高层发物体速度，重排椅子假定路径无障碍，取下一把仍需遥操作。双臂示范和双机器人方案只在仿真比较。 |

## 对 Wiki 的映射

- [RobotMover 实体](../../wiki/entities/paper-robotmover.md)

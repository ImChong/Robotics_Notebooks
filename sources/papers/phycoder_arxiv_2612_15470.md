# Phycoder：用高效强化学习训练原生机器人使用模型 / Phycoder: Physical Coding Model via Efficient Reinforcement Learning for Generalizable and Native Robot-Use

- **类型：** paper（arXiv 预印本）
- **原文：** [arXiv v1](https://arxiv.org/abs/2612.15470v1) · [PDF](https://arxiv.org/pdf/2612.15470v1) · [HTML](https://arxiv.org/html/2612.15470v1)
- **项目页：** <https://manifoldai-research.github.io/phycoder/>
- **作者：** Xvyuan Liu、Honglin Zhang（共同贡献），Zhiheng Zheng 等；Chen Gao、Yong Li 通讯
- **机构：** 清华大学、Manifold AI、中关村学院、西安交通大学
- **版本：** v1，2026-12-09 UTC（北京时间 12 月 10 日）
- **核对范围：** arXiv v1 正文（执行接口、SPARK、主实验、消融及局限）和附录的热启动、评测分项与提示词；核对官方项目页及其静态网站源码。
- **通读：** 已完成
- **一句话说明：** Phycoder 用有界物理回执和 SPARK 仿真强化学习，让视觉语言模型生成可执行的 6 自由度末端路点块；作者报告 LIBERO 平均 75.0%，真机公开材料为定性演示。

## 原文核对与 wiki 映射

1. **接口（§3.1）**：当前主相机/腕相机 RGB、末端与夹爪状态、可选首帧和有界执行回执组成提示；模型生成 URDF 基座坐标系下的多路点动作块，IK 执行后回传实测变化。对 wiki 的映射：状态与动作契约。
2. **训练（§3.2–3.3）**：同初态编组，以仿真终局二值奖励计算相对优势；区别分叉后的失败或冗长尾部，平衡思考与动作/记忆梯度，并用前沿采样、按派发序排队和同初态成功回放。对 wiki 的映射：训练流程。
3. **评测（表 1、附录）**：LIBERO 75.0%（基座 8.1%、PEAR 74.4%）；3.1k 对 33k 为按 BF16 吞吐换算的 H100 等效小时；附录热启动 81.35% 不属于从 Base 开始的主设定。项目页的 Franka 演示不提供对照成功率。对 wiki 的映射：分项比较与复现边界。

对应 [论文详情](../../wiki/entities/paper-phycoder.md)、[项目页归档](../sites/phycoder.md)。

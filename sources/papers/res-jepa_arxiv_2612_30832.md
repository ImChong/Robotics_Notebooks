# Res-JEPA: Residual Prediction for Latent World Modeling

- **类型：** paper
- **机构：** 南方科技大学、南洋理工大学、新加坡管理大学
- **作者：** Dongao Cai、Bohan Hou、Jiahua Dong、Jiuning Gu、Xianjing Han、Na Zheng、Jianfei Yang、Xuemeng Song
- **日期：** 2026-12-18（arXiv v1 投稿）
- **arXiv：** [2612.30832v1](https://arxiv.org/abs/2612.30832v1)
- **原文：** [HTML](https://arxiv.org/html/2612.30832v1) · [PDF](https://arxiv.org/pdf/2612.30832v1)
- **核对范围：** arXiv v1 HTML § 1–5、表 1–5、图、附录 A–C（数据、实现、多种子和物理监督对照）。原文与按标题检索均未确认有公开官方实现。
- **通读：** 已完成

## 原文要点

- 方法：保留当前潜表示，仅以候选动作为条件预测它造成的变化，用于视觉目标闭环规划。
- 结果：OGBench-Cube、Push-T、Reacher、Two-Room 平均 92.20%，Cube 95.40%。消融中关闭 PRAG/PTG 后残差式 89.00% 与直接预测 88.80% 相近；加显式监督时差距更明显。
- 证据边界：结果为模拟基准，不是四类真机。视觉描述有不同观测依赖；三轮规划评估不是三次独立训练，附录另外报告 Cube 训练种子。
- **对 wiki 的映射：** [Res-JEPA：预测动作引起的潜表示残差](../../wiki/entities/paper-res-jepa.md)

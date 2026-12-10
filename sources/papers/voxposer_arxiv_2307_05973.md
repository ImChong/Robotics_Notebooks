# VoxPoser: Composable 3D Value Maps for Robotic Manipulation with Language Models（arXiv:2307.05973）

> 来源归档（ingest · 原文论文）

- **标题：** VoxPoser: Composable 3D Value Maps for Robotic Manipulation with Language Models
- **作者：** Wenlong Huang, Chen Wang, Ruohan Zhang, Yunzhu Li, Jiajun Wu, Li Fei-Fei（Stanford University, UIUC）
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2307.05973>
- **项目页：** <https://voxposer.github.io>
- **代码：** <https://github.com/huangwl18/VoxPoser>
- **入库日期：** 2026-12-10
- **通读：** 已完成
- **核查说明：** 已核对 `arXiv:2307.05973v2` PDF 全文框架（VLM+LLM 组合 3D Affordance/Avoidance/Rotation/Gripper Value Maps + 基于模型的零样本闭环轨迹规划 + 在线接触动力学学习）。

## 核心要点

- 通过 LLM 代码生成能力调用视觉-语言模型将自由格式自然语言指令锚定到观测空间中的 3D 体素价值图（value map），避免受限于预定义运动原语。
- 组合后的 3D Affordance、Avoidance、Rotation 与 Gripper Value Map 直接驱动基于模型的运动规划器，在仿真和真机日常操作任务中实现闭环抗动态扰动执行。
- 针对接触丰富操作场景，支持利用在线交互经验高效学习动力学模型，兼顾可解释性与轨迹约束能力。

## 对 wiki 的映射

- 实体页：[VoxPoser](../../wiki/entities/paper-voxposer.md)

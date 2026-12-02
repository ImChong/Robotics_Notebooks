# HoloMotion-1 Technical Report（arXiv:2605.15336）

> 来源归档（ingest）

- **标题：** HoloMotion-1 Technical Report
- **缩写：** **HoloMotion-1**
- **类型：** paper / humanoid motion foundation model / zero-shot whole-body motion tracking
- **arXiv：** <https://arxiv.org/abs/2605.15336>（[HTML v2](https://arxiv.org/html/2605.15336v2)）
- **PDF：** <https://arxiv.org/pdf/2605.15336v2>
- **作者：** Maiyue Chen, Kaihui Wang, Bo Zhang, Xihan Ma, Zhiyuan Yang, Yi Ren, Qijun Huang, Zihao Zhu, Yucheng Wang, Zhizhong Su（Horizon Robotics）
- **入库日期：** 2026-05-18
- **版本：** arXiv:2605.15336v2，2026-05-19。
- **核对范围：** 2026-12-02 对照 20 页 PDF 与 HTML v2 全文：背景、§3 任务与模型及序列级优化、§4 系统管线、§5 数据/仿真评测/效率/真机演示、§6–7 结论与展望。未运行原文实验。
- **通读：** 已完成
- **一句话说明：** 面向 **零样本全身运动跟踪** 的人形 **运动基础模型**：以 **野外视频重建动作为主、MoCap 与自采动作为辅** 的混合语料规模化训练；策略为 **稀疏 MoE Transformer + KV-cache 推理** 与 **序列级 PPO**，在未见数据集上泛化并在 **无任务特化微调** 下迁移真机。

## 原文要点

- **数据范式：** **大规模混合运动语料**——**野外视频重建运动**提供主要 **多样性**，**精选 MoCap + 室内自采** 提供 **高保真监督与部署向覆盖**；相对纯 MoCap 训练显著拓宽行为、视角与风格覆盖，但引入重建噪声、域失配与质量不均。
- **建模：** **大容量时序建模**；**稀疏激活 MoE Transformer**，推理端 **KV-cache** 以满足 **实时闭环** 延迟；**序列级训练策略** 提升长片段上的学习效率（论文报告相对基线在效率与跟踪误差上的大幅改进，具体数字以原文为准）。
- **任务表述：** 目标条件 **POMDP**；观测含本体感知与带 **短 horizon 前瞻** 的参考运动特征；奖励为 **稠密跟踪 + 稳定性/正则** 组合；低层为 **归一化关节目标 + PD 力矩** 接口。
- **实验：** **五个未见** 运动数据集零样本评测；相对最强基线（Sonic）**全局 MPKPE 约降 40%**；**KV-cache 推理最高约 11×**、**序列级 PPO 训练最高约 22×** 效率；**直接真机迁移**（无任务特化微调）。
- **规模（v1.3+ 工程对齐）：** 混合语料 **2000+ h**；策略容量至 **0.4B** 参数量级（以官方 README / 权重发布为准）。

## 官方工程与分发（与仓库正文一致）

- 代码：<https://github.com/HorizonRobotics/HoloMotion>
- 文档站：<https://horizonrobotics.github.io/robot_lab/holomotion>（Horizon Robotics GitHub Pages 路径，与社区 `fan-ziqi/robot_lab` 扩展库 **同名不同主体**）
- 权重：<https://huggingface.co/HorizonRobotics/HoloMotion_models>
- Docker：<https://hub.docker.com/r/horizonrobotics/holomotion>

## 对 wiki 的映射

- 沉淀实体页：[`wiki/entities/holomotion.md`](../../wiki/entities/holomotion.md)
- 互链参考：[SONIC](../../wiki/entities/nvidia-sonic.md)、[BFM](../../wiki/entities/paper-behavior-foundation-model-humanoid.md)、[Foundation Policy](../../wiki/concepts/foundation-policy.md)、[AMASS](../../wiki/entities/amass.md)、[模仿学习 / PPO](../../wiki/methods/imitation-learning.md)

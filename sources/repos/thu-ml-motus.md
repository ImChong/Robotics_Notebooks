# thu-ml/Motus

- **类型：** 官方源码
- **版本：** [88f6fe30](https://github.com/thu-ml/Motus/tree/88f6fe30c62af033874b0a2e48ad1cbdaf12cfdf)，2026-12-07 核对
- **项目页：** <https://motus-robotics.github.io/motus>
- **论文：** <https://arxiv.org/abs/2512.13030v2>
- **代码：** <https://github.com/thu-ml/Motus>
- **模型：** [项目发布账号](https://huggingface.co/motus-robotics)，所需检查点路径见对应运行指南。

## 工程入口

- `INFERENCE.md` 给出 RoboTwin 和单张图像推理两条路径。单图示例在 `inference/real_world/Motus/inference_example.py`，使用图像、任务指令和配置指定的权重。
- `inference/real_world/Motus/models/motus.py` 的活动 `inference_step` 使用联合注意力和 Euler 更新，同时去噪视频与动作。该文件另保留注释中的替代求解器实现。
- `TRAINING.md` 描述视频与潜动作预训练、目标机器人微调的配置和数据要求。

## 对 wiki 的映射

- [Motus](../../wiki/entities/paper-sa-2512-13030-motus-a-unified-latent-action-world-model.md)
- [Motus 论文归档](../papers/motus_arxiv_2512_13030.md)

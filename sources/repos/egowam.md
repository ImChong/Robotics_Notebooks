# GaTech-RL2/EgoWAM

- **类型：** 官方源码
- **版本：** [c87617fe](https://github.com/GaTech-RL2/EgoWAM/tree/c87617fe37a6ed6a951e6b176ad552200c425c93)，2026-12-07 核对
- **项目页：** <https://gatech-rl2.github.io/egowam.github.io/>
- **论文：** <https://arxiv.org/abs/2607.08436>
- **代码：** <https://github.com/GaTech-RL2/EgoWAM>
- **数据与权重：** 以仓库 README 的 release、quickstart 和安装说明为准。部分实验设置有外部资产或预处理依赖。

## 工程入口

- `egowam/trainHydra.py` 是 Hydra / Lightning 训练入口。通过配置选择 BC、像素、DINO 或 3D Flow 的模型与数据分支，再构建训练集和验证集。
- `egowam/pl_utils/pl_model.py` 将策略的批次处理、前向训练与损失计算接入 Lightning。
- 仓库中的 RoboTwin 部署与评测脚本是训练后的独立路径。

## 对 wiki 的映射

- [EgoWAM 论文实体](../../wiki/entities/paper-egowam-egocentric-human-wam-co-training.md)
- [EgoWAM 论文归档](../papers/egowam_arxiv_2607_08436.md)
- [EgoWAM 项目页归档](../papers/egowam.md)

# AIGeeksGroup/DeltaWAM

> 来源归档（ingest）

- **标题：** DeltaWAM
- **类型：** repo
- **链接：** <https://github.com/AIGeeksGroup/DeltaWAM>
- **项目页：** <https://aigeeksgroup.github.io/DeltaWAM>
- **论文：** [arXiv:2609.28811](../papers/deltawam_arxiv_2609_28811.md)
- **入库日期：** 2026-09-27
- **一句话说明：** 双臂 manipulation **Delta World Action Model**：预测 **视觉增量 + 动作增量**，锚点缓存降低 WAM 算力。

## 开源状态（2026-09-27）

**已开源** — 项目页与 GitHub 互指；训练/评测以 README 为准。

## 对 wiki 的映射

- [paper-deltawam.md](../../wiki/entities/paper-deltawam.md)

## 固定源码复核

- [`0eaf4b8f` 入口](https://github.com/AIGeeksGroup/DeltaWAM/blob/0eaf4b8fee412f9de5f91f8b0b9b5fb5f56509ee/experiments/robotwin/fastwam_policy/deploy_policy.py)：代码包含可分支的完整推理和 DeltaKV 缓存推理，不意味着脚本的不同选项都在论文统一测时。图为 RoboTwin 适配器，不是实机驱动。
- 按稳定提交静态读代码；未安装依赖、加载检查点或运行仿真/真机。

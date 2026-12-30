# unidex-ai/UniDex（官方仓库）

- **仓库：** <https://github.com/unidex-ai/UniDex>
- **类型：** repo
- **关联论文：** <https://arxiv.org/abs/2603.22264>（CVPR 2026）
- **项目页：** <https://unidex-ai.github.io/>
- **权重与标注：** <https://huggingface.co/UniDex-ai/UniDex>
- **许可：** README 徽章标 MIT，但 GitHub API 核查 `license: null`（根目录未见独立 `LICENSE` 文件，商用前须向作者确认）
- **最近推送：** 2026-03-31（核查日 2026-12-30，207 stars）
- **开放状态：** **部分开源（预处理/重定向工具链 + 推训脚本骨架 + HF 权重已发布；核心训练脚本首行注明开发中；无独立全量打包数据集下载）**

## 核对的目录与入口

- `scripts/`：`process_HOI4D.py`、`process_Taco.py`、`cache_dataset.py`、`download_sam2_and_WiLoR.sh`、`move_pretrained_uni3d.sh`、`vis_pcd.py`
- `HandAdapter/`：`hand_processor.py`（支持 `--hand_type {Allegro, Ability, Inspire, Leap, Oymotion, Shadow, Wuji, Xhand}`、`--dataset {H2o, HOI4D, Hot3D, Taco}`）、`visualizer.py`（Web 交互调节 dummy base 与 IK 参数）、`cache_dataset_metadata.py`、`urdf/`
- `src/unidex/`：`unidex.py`、`joint_model.py`、`paligemma_modules.py`、`modules.py`、`mixture.py`、`lora.py`
- `config/`：`train.yaml`、`finetune.yaml`、`dataset/`、`model/`
- `train.py` / `finetune.py`：基于 PyTorch Lightning + Hydra 的 `LightningTrainingWrapper` 与 `MixtureDataset`（**实读源码首行均标注 `# ! In development, not ready for use.`**）
- 外部依赖：PyTorch3D、`manopth`、Uni3D、PaliGemma、MANO、SAM2/WiLoR（Taco 预处理可选）

## 关联归档

- 论文摘录：[unidex_arxiv_2603_22264.md](../papers/unidex_arxiv_2603_22264.md)
- 项目页：[unidex.md](../sites/unidex.md)
- wiki 实体页：[paper-unidex.md](../../wiki/entities/paper-unidex.md)

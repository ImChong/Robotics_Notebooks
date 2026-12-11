# AMAP-ML/DreamX-World 官方仓库

> 来源归档（repo）

- **标题：** DreamX-World: A General-Purpose Interactive World Model
- **类型：** repo
- **机构：** 阿里巴巴高德（AMAP-ML / GD-ML）
- **链接：** <https://github.com/AMAP-ML/DreamX-World>
- **项目页仓（静态站）：** <https://github.com/AMAP-ML/DreamX_World>（对应 <https://amap-ml.github.io/DreamX-World> 与官网 <https://www.dreamx-world.com>）
- **论文：** [arXiv:2606.16993](https://arxiv.org/abs/2606.16993)（归档见 [`sources/papers/sun_awesome_wm_2606_16993_dreamx-world-1-0-a-general-purpose-inter.md`](../papers/sun_awesome_wm_2606_16993_dreamx-world-1-0-a-general-purpose-inter.md)）
- **许可证：** Apache-2.0（代码仓 `LICENSE`；HF 权重 `GD-ML/DreamX-World-5B` 标注 MIT）
- **入库日期：** 2026-12-11
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2606-16993-dreamx-world-1-0-a-general-purpose-interactive-w.md`](../../wiki/entities/paper-sa-2606-16993-dreamx-world-1-0-a-general-purpose-interactive-w.md)

## 开源状态核查（2026-12-11）

- **部分开源（推理代码 + 5B 权重公开）：** 仓库包含 `inference_ar_forcing.py`（接 `pipeline/pipeline_causal_camera.py` 的 `CausalCameraInferencePipeline`）、`inference_dreamx5b.py`、`inference_README.md`、`models/prope_utils.py` 与 `wan/modules/causal_camera_model_2_2_prope_infinity.py`，并发布 HF/ModelScope 上的 `GD-ML/DreamX-World-5B`（约 3,211 次下载）和 `GD-ML/DreamX-World-5B-Cam`（约 1,124 次下载）。
- **未公开边界：** 未公开 SFT / DiffusionNFT / Causal Forcing / DMD 训练脚本与 Unreal/游戏评测数据；README Roadmap 中的 `DreamX-World-14B-Cam` 与音视频联合生成模型尚在规划中（未打勾）。

## 对 wiki 的映射

- [`wiki/entities/paper-sa-2606-16993-dreamx-world-1-0-a-general-purpose-interactive-w.md`](../../wiki/entities/paper-sa-2606-16993-dreamx-world-1-0-a-general-purpose-interactive-w.md)
- [`wiki/entities/alibaba.md`](../../wiki/entities/alibaba.md)

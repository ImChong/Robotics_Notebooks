# MCG-NJU/MixFormer：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/MCG-NJU/MixFormer
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、`README.md`、`LICENSE`、`tracking/train.py`、`tracking/video_demo.py`、`tracking/run_video_demo.sh`、`tracking/train_mixformer_cvt.sh`、`tracking/train_mixformer_vit.sh`、`tracking/train_mixformer_convmae.sh`、`lib/train/run_training.py`、`lib/train/train_script_mixformer.py`、`lib/test/evaluation/running.py` 与 `external/AR/ltr/run_training.py`（提交 `8b87088f45`）。
- **通读：** 已完成
- **核对的提交：** `8b87088f45af02c614a277176c63181261e93de3`
- **README：** https://github.com/MCG-NJU/MixFormer/blob/8b87088f45af02c614a277176c63181261e93de3/README.md
- **维护方短描述：** \[CVPR 2022 Oral & TPAMI 2024\] MixFormer: End-to-End Tracking with Iterative Mixed Attention - GitHub - MCG-NJU/MixFormer: \[CVPR 2022 Oral
- **文档段落：** 入门指引、训练说明、数据入口说明
- **核对结论：** MixFormer（CVPR 2022 Oral & TPAMI 2024 扩展版 MixViT / MixViT-ConvMAE）是南京大学 MCG 团队开源的端到端视觉单目标跟踪框架，以目标-搜索区域混合注意力（Mixed Attention Module, MAM）骨干和简单角点预测头取代传统独立特征融合模块，无需后处理即可直接回归目标边界框。仓库基于 PyTorch 构建，支持 CvT、ViT 与 ConvMAE 三种骨干及两阶段训练流程：阶段一在 LaSOT/GOT-10k/COCO/TrackingNet 上通过 `tracking/train.py` -> `lib/train/run_training.py` -> `lib/train/train_script_mixformer.py`（`LTRTrainer` + `MixFormerActor`，CIoU 与 L1 损失）训练基础跟踪器；阶段二加载 `--stage1_model` 训练在线分数预测模块 SPM（增加 BCE 损失以支持动态模板更新）。推理与演示入口包括 `tracking/video_demo.py`（通过 `lib.test.evaluation.Tracker`）与多 GPU 评测器 `lib/test/evaluation/running.py`，并内嵌用于 VOT2020 掩膜细化的 `external/AR` 模块。项目采用 MIT 协议开源；本次核对仅基于静态源码阅读，未下载跟踪数据集、预训练权重或运行训练评测。
- [README.md](https://github.com/MCG-NJU/MixFormer/blob/8b87088f45af02c614a277176c63181261e93de3/README.md)
- [tracking/train.py](https://github.com/MCG-NJU/MixFormer/blob/8b87088f45af02c614a277176c63181261e93de3/tracking/train.py)
- [lib/train/train_script_mixformer.py](https://github.com/MCG-NJU/MixFormer/blob/8b87088f45af02c614a277176c63181261e93de3/lib/train/train_script_mixformer.py)
- [tracking/video_demo.py](https://github.com/MCG-NJU/MixFormer/blob/8b87088f45af02c614a277176c63181261e93de3/tracking/video_demo.py)

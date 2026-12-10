---
type: entity
status: complete
project_id: repo-mcg-nju-mixformer
updated: '2026-12-10'
tags:
- repo
- github
summary: MCG-NJU/MixFormer 的独立仓库级详情；梳理 MixFormer 迭代混合注意力跟踪架构、CvT/ViT/ConvMAE 两阶段训练（含 SPM）及多 GPU 评测与视频推理入口。
code: https://github.com/MCG-NJU/MixFormer
repository_owner: MCG-NJU
original:
- ../../sources/repos/repo-mcg-nju-mixformer.md
sources:
- ../../sources/repos/repo-mcg-nju-mixformer.md
related:
- ../methods/robot-visual-perception.md
- ../methods/visual-representation-learning.md
---

# MixFormer 仓库详情 | MCG-NJU/MixFormer

## 一句话定义

`MCG-NJU/MixFormer` 是端到端视觉目标跟踪方法 MixFormer（CVPR 2022 Oral）及其扩展版本 MixViT / MixViT-ConvMAE（TPAMI 2024）的官方 PyTorch 实现，通过混合注意力模块同时完成模板与搜索区域的特征提取与信息交互。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| MAM | Mixed Attention Module | 混合注意力模块，在骨干网络每一层联合建模模板特征与搜索区域特征交互 |
| SPM | Score Prediction Module | 分数预测模块，阶段二在线模型用于评估候选动态模板的置信度并控制更新 |
| DDP | DistributedDataParallel | PyTorch 分布式多卡数据并行训练方式，`tracking/train.py` 默认启用的模式 |
| CIoU | Complete Intersection over Union | 完整交并比损失，与 L1 损失联合用于边界框回归监督 |

## 为什么重要

在无人机跟飞、移动机器人视觉伺服与长时目标跟踪中，传统孪生网络（Siamese）需要将特征提取与互相关融合解耦，且往往依赖余弦窗等启发式后处理。MixFormer 以紧凑的纯混合注意力架构直接输出边界框，支持动态模板在线更新，同时作为多个 VOT 冠军方案的基础组件。

## 核心机制与资料入口

仓库默认分支为 `main`，基于 PyTracking 与 STARK 代码结构演化而来，采用 MIT 协议开源：

1. **多骨干混合注意力与两阶段训练（`lib/models/`、`lib/train/`）**：
   - 支持 **CvT**（`mixformer_cvt`）、**ViT**（`mixformer_vit`）与 **ConvMAE**（`mixformer_convmae`）三类骨干及各自带在线更新分数的 `*_online` 变体。
   - **Stage 1（基础跟踪器训练）**：`lib/train/train_script_mixformer.py` 构建模型与 `MixFormerActor`，采用 `ciou_loss` 与 `l1_loss` 联合监督，经 `LTRTrainer`（支持 AMP 混合精度与梯度累积 `ACCUM_ITER`）在 LaSOT、GOT-10k、COCO 与 TrackingNet 上训练。
   - **Stage 2（SPM 在线分数头训练）**：通过 `--stage1_model` 加载阶段一权重，启用 `run_score_head=True` 并追加 `BCEWithLogitsLoss` 监督动态模板打分。另支持知识蒸馏训练分支（`lib/train/train_script_distill.py`）。
2. **训练调度与路径管理（`tracking/`、`experiments/`）**：
   - 使用前运行 `tracking/create_default_local_file.py` 生成 `lib/train/admin/local.py` 与 `lib/test/evaluation/local.py` 路径配置。
   - `tracking/train.py` 根据 `--mode single|multiple` 拼接命令行调用 `lib/train/run_training.py`（多卡模式通过 `torch.distributed.launch` 启动，默认 `nproc_per_node` 可配置）。
3. **评测、视频演示与 VOT 掩膜细化（`lib/test/`、`external/AR/`）**：
   - `lib/test/evaluation/running.py` 提供多 GPU 序列级并发评测与预测框/耗时/置信度落盘；`tracking/video_demo.py`（示例命令见 `tracking/run_video_demo.sh`）支持传入 `--optional_box` 与在线更新参数 `--params__update_interval`、`--params__online_sizes` 运行视频测试。
   - `external/AR/` 内嵌 Alpha-Refine 模块（含 `PreciseRoIPooling` CUDA/C 扩展），用于 VOT2020 掩膜评测（`MixFormer+AR`）。

### 两阶段训练与推理流程

```mermaid
flowchart LR
    A["数据集与预训练骨干 (CvT / ViT-MAE / ConvMAE)"] --> B["Stage 1: 基础 MixFormer 训练 (CIoU + L1)"]
    B --> C["Stage 2: 在线分支 *_online 训练 SPM (CIoU + L1 + BCE)"]
    C --> D["基准评测 (LaSOT / GOT-10k / TrackingNet / VOT2020+AR)"]
    C --> E["tracking/video_demo.py 视频推理与动态模板更新"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "tracking/train.py / video_demo.py"
    participant Runner as "lib/train/run_training.py"
    participant Script as "lib/train/train_script_mixformer.py"
    participant Trainer as "LTRTrainer & MixFormerActor"
    participant Eval as "Tracker / running.py"

    CLI->>Runner: 解析 --script / --config / --stage1_model 并启动单卡或 DDP
    Runner->>Runner: 根据 --distill 选择 train_script_mixformer 或 distill
    Runner->>Script: run(settings) 加载 experiments/<script>/<config>.yaml
    Script->>Script: build_dataloaders() & build_mixformer_*(cfg)
    Script->>Trainer: 创建 MixFormerActor(ciou, l1, 可选 score) 与 LTRTrainer
    Trainer->>Trainer: trainer.train(EPOCH) 迭代训练并保存检查点

    CLI->>Eval: video_demo.py 初始化 Tracker(name, param, "video")
    Eval->>Eval: 读取首帧框 (--optional_box) 与待测视频逐帧跟踪输出
```

> 图依据：`tracking/train.py`、`lib/train/run_training.py`、`lib/train/train_script_mixformer.py`、`tracking/video_demo.py` 与 `lib/test/evaluation/running.py` 源码。

## 工程实践

- **环境与 PyTorch 版本**：README 推荐 Python 3.6 与 `install_pytorch17.sh`；同时 `tracking/train.py` 使用 `torch.distributed.launch` 启动分布式训练，在较新 PyTorch（2.x）环境中需注意替换为 `torchrun` 或适配接口。
- **两阶段权重依赖**：训练 `*_online` 变体前必须先获取 Stage 1 权重或完成 Stage 1 训练，并通过 `--stage1_model` 传入；Stage 1 骨干权重（CvT / ViT-MAE / ConvMAE）路径需写入 `experiments/` 对应 YAML 的 `MODEL:BACKBONE:PRETRAINED_PATH`。
- **VOT2020 额外编译**：若运行 `MixFormer+AR`，需额外配置 `external/AR/`（含 `PreciseRoIPooling` CUDA 编译）与 `vot-toolkit`。

## 局限

本文档是对上游提交 `8b87088f45` 的静态源码与配置文件核对，并非训练耗时或跟踪指标复现报告。未在本地下载 LaSOT/GOT-10k/TrackingNet 数据集或预训练模型，也未复测 README 中所列的 EAO/AO/AUC 基准成绩。

## 关联页面

- [robot-visual-perception](../methods/robot-visual-perception.md)
- [visual-representation-learning](../methods/visual-representation-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/MCG-NJU/MixFormer)
- [核对的 README](https://github.com/MCG-NJU/MixFormer/blob/8b87088f45af02c614a277176c63181261e93de3/README.md)
- [训练分发入口 tracking/train.py](https://github.com/MCG-NJU/MixFormer/blob/8b87088f45af02c614a277176c63181261e93de3/tracking/train.py)
- [训练核心脚本 train_script_mixformer.py](https://github.com/MCG-NJU/MixFormer/blob/8b87088f45af02c614a277176c63181261e93de3/lib/train/train_script_mixformer.py)
- [视频演示入口 video_demo.py](https://github.com/MCG-NJU/MixFormer/blob/8b87088f45af02c614a277176c63181261e93de3/tracking/video_demo.py)
- [档案与版本信息](../../sources/repos/repo-mcg-nju-mixformer.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)

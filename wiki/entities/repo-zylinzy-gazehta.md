---
type: entity
status: complete
project_id: repo-zylinzy-gazehta
updated: '2026-12-10'
tags:
- repo
- github
summary: zylinzy/GazeHTA 的独立仓库级详情；ICRA 2025 基于扩散模型视觉先验与头-目标关联的端到端视线目标检测实现。
code: https://github.com/zylinzy/GazeHTA
repository_owner: zylinzy
original:
- ../../sources/repos/repo-zylinzy-gazehta.md
sources:
- ../../sources/repos/repo-zylinzy-gazehta.md
related:
- ../methods/robot-visual-perception.md
- ../methods/visual-representation-learning.md
---

# GazeHTA 仓库详情 | zylinzy/GazeHTA

## 一句话定义

`zylinzy/GazeHTA` 是 ICRA 2025 论文《GazeHTA: End-to-end Gaze Target Detection with Head-Target Association》的官方 PyTorch 训练与评估代码仓库，利用预训练扩散模型（Stable Diffusion v1.5）多尺度视觉先验完成端到端多人头部检测与注视目标关联。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| HTA | Head-Target Association | 将图像中多个行人头部与各自注视目标热图配对关联的机制 |
| VPD | Visual Perception with Diffusion | `src/vpd/models.py` 复用预训练扩散 UNet 提取感知特征的框架 |
| GOTD | Gaze Object / Target Detection | `GOTDSetCriterion` 与 `GOTDEvaluation` 对应的集合预测与匹配评测模块 |
| AUC | Area Under Curve | `HeatmapAUC.py` 衡量预测视线热图与标注一致性的核心指标 |

## 为什么重要

在人机交互与社交机器人场景中，常规视线估计方法往往需要外部先验头部检测器并逐人裁剪图像，难以端到端建模场景中多人头部的空间关联。GazeHTA 在视觉侧引入 Stable Diffusion v1.5 UNet 作为强语义与空间特征主干，通过基于查询（`num_queries=20`）的匈牙利二分图匹配同时预测头部框热图、视线目标热图、视场内外概率（watch-outside）及头-目标连接图。

## 核心机制与资料入口

仓库以 `run_train.py` 为配置入口脚本，驱动 `src/train_gaze.py` 执行完整训练与评估闭环：

1. **数据集加载与伪标签（`src/data/`、`datasets/`）**：`DatasetFactory.get_by_name()` 支持 `data_gazefollow`（GazeFollow 扩展版）与 `data_videoAttTarget`（VideoAttentionTarget）；仓库内置 `datasets/` 下通过 YOLOv5 头部检测器生成的 `*_heads_yolov5.csv` 伪标签及验证集索引 `.npy` 文件，`DatasetBase` 负责随机翻转、裁剪、缩放与归一化。
2. **扩散视觉主干与端到端架构（`src/model/GazeHTA.py`、`src/vpd/`、`src/ldm/`）**：`Encoder` 实例化 Stable Diffusion v1.5 配置，保留冻结的 `encoder_vq` 编码器并移除冗余文本条件与解码器，经 `UNetWrapper`（时间步 `t=1`、无条件文本上下文 `[None]`）抽取四层 UNet 特征后拼接下采样；解码部分结合 `GazeInOutLight` 与多头预测头输出头部、视线与连接特征图。
3. **匈牙利匹配损失与评测（`src/criteria/`、`src/matchers/`）**：`GOTDSetCriterion` 借助 `HungarianMatcher` 对头部热图、视线热图、视场内外权重配对计算损失；`GOTDEvaluation` 在推理期综合头部峰值置信度、视线峰值置信度及头-目标连线响应分数，评测 `HeatmapAUC`、平均/最小距离误差与 `HeadGazePairAP`。

### 项目流程

```mermaid
flowchart LR
    A["GazeFollow / VideoAttentionTarget 图像与 YOLOv5 头部伪标签"] --> B["DatasetFactory 加载与增强"]
    B --> C["GazeHTA Encoder (冻结 VQ + Stable Diffusion UNetWrapper)"]
    C --> D["多查询解码头 (头部热图 / 视线热图 / 视场内外 / 连接图)"]
    D --> E["HungarianMatcher + GOTDSetCriterion 监督训练"]
    D --> F["GOTDEvaluation 计算 AUC / 距离误差 / PairAP"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Runner as "run_train.py"
    participant Train as "src/train_gaze.py (Train)"
    participant Data as "CustomDatasetDataLoader"
    participant Model as "GazeHTA (UNetWrapper)"
    participant Eval as "GOTDSetCriterion / GOTDEvaluation"

    Runner->>Train: "拼接超参 CLI 命令并调用 python3.8 train_gaze.py"
    Train->>Data: "通过 DatasetFactory 构建训练与测试 DataLoader"
    Train->>Model: "初始化 GazeHTA 并加载 Stable Diffusion v1.5 权重"
    loop "每个 Epoch"
        Train->>Model: "train_one_epoch() 前向抽取扩散特征并预测热图"
        Model->>Eval: "GOTDSetCriterion 执行匈牙利匹配并反传损失"
        Train->>Eval: "validate() 与 Evaluate() 计算 AUC、距离与 HeadGazePairAP"
    end
```

> 图依据：`run_train.py`、`src/train_gaze.py`、`src/model/GazeHTA.py`、`src/data/dataset.py` 与 `src/criteria/GOTDEvaluation.py`。

## 工程实践

- **硬编码路径与运行方式**：`run_train.py` 顶部需先将 `home_dir = '/path/to/the/working/folder/src/'` 改为实际本地目录；支持在 `run_train.py` 中切换 `dataset_mode`（`data_videoAttTarget` 或 `data_gazefollow`）与 `eval_only` 模式。
- **外部预训练权重与环境版本**：README 指定 Python 3.8.5 + PyTorch 1.13.1（CUDA 11.7）+ `pytorch-lightning==1.4.2` + `mmengine`；训练前需自行获取 Stable Diffusion v1.5 checkpoint 放入 `checkpoints/` 目录，且评估权重托管于 Google Drive。
- **确定性设置与工程细节**：`src/train_gaze.py` 显式固定随机种子 `1234` 并启用 `torch.use_deterministic_algorithms(True, warn_only=True)`；仓库 `src/` 下附带提交了一批 `.pyc` 缓存文件且未设顶层 `LICENSE` 文件。

## 局限

本文档仅在固定提交 `be9b4f8` 完成入口脚本、数据加载、模型主干与评测准则的静态核对，未下载 Stable Diffusion v1.5 权重、GazeFollow/VideoAttentionTarget 数据集或预训练模型运行训练与评估；二维图像空间中的注视热图检测亦不等同于真实眼动仪的三维视线角精度，且仓库缺少明确开源许可证。

## 关联页面

- [robot-visual-perception](../methods/robot-visual-perception.md)
- [visual-representation-learning](../methods/visual-representation-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/zylinzy/GazeHTA)
- [核对的 README](https://github.com/zylinzy/GazeHTA/blob/be9b4f82530e467525e6f2650d6b211b59a16bb9/README.md)
- [启动包装脚本 run_train.py](https://github.com/zylinzy/GazeHTA/blob/be9b4f82530e467525e6f2650d6b211b59a16bb9/run_train.py)
- [训练与评估主程序 train_gaze.py](https://github.com/zylinzy/GazeHTA/blob/be9b4f82530e467525e6f2650d6b211b59a16bb9/src/train_gaze.py)
- [模型架构 GazeHTA.py](https://github.com/zylinzy/GazeHTA/blob/be9b4f82530e467525e6f2650d6b211b59a16bb9/src/model/GazeHTA.py)
- [档案与版本信息](../../sources/repos/repo-zylinzy-gazehta.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)

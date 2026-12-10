---
type: entity
status: complete
project_id: repo-xiaoyushi97-flowformerplusplus
updated: '2026-12-10'
tags:
- repo
- github
summary: XiaoyuShi97/FlowFormerPlusPlus 的仓库级技术档案；CVPR 2023 光流估计掩码成本体自编码预训练框架（PerCostFormer3 + 分块滑窗推理）。
code: https://github.com/XiaoyuShi97/FlowFormerPlusPlus
repository_owner: XiaoyuShi97
original:
- ../../sources/repos/repo-xiaoyushi97-flowformerplusplus.md
sources:
- ../../sources/repos/repo-xiaoyushi97-flowformerplusplus.md
related:
- ../methods/robot-visual-perception.md
- ../methods/visual-representation-learning.md
---

# FlowFormerPlusPlus 仓库详情 | XiaoyuShi97/FlowFormerPlusPlus

## 一句话定义

`XiaoyuShi97/FlowFormerPlusPlus` 是 CVPR 2023 论文《FlowFormer++: Masked Cost Volume Autoencoding for Pretraining Optical Flow Estimation》的官方 PyTorch 实现，通过掩码成本体自编码预训练提升 Transformer 光流估计模型的表征能力。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| MAE | Masked Autoencoding | 掩码自编码预训练范式，仓库将其迁移至 4D 相关性成本体空间（`pretrain_FlowFormer_maemask.py`） |
| GMA | Global Motion Aggregation | 全局运动聚合模块，嵌入 `PerCostFormer3` 解码器中用于处理遮挡区域光流传播 |
| EPE | Endpoint Error | 端点误差，光流预测与真值矢量之间的欧氏距离（`evaluate_FlowFormer_tile.py` 统计 `epe_list`） |
| AMP | Automatic Mixed Precision | 自动混合精度训练（`torch.cuda.amp.GradScaler`），用于降低高分辨率训练显存 |

## 为什么重要

稠密光流真值数据集（如 FlyingChairs、Sintel、KITTI）标注成本极高且规模有限，限制了基于 Transformer 的成本体编码器（FlowFormer）的泛化表现。`FlowFormerPlusPlus` 引入无需光流标签的视频帧掩码成本体自编码预训练（在 YouTubeVOS 上将 50% 成本体掩蔽并重建），结合分块加权滑窗评测（tiling）和高斯权重融合策略，在 Sintel 与 KITTI 基准上实现了优异的跨场景光流精度。

## 核心机制与资料入口

根据 `configs/`、训练入口及 `evaluate_FlowFormer_tile.py`，仓库核心机制分为三部分：
1. **模型与配置体系（`core/FlowFormer/PerCostFormer3/` & `configs/`）**：各阶段 YACS 配置统一指向 `transformer = 'percostformer3'`，特征提取与上下文网络（`fnet`/`cnet`）采用 `twins`，配合 `encoder_depth=3`、`decoder_depth=12`、`cost_latent_token_num=8` 与 `GMA`/`GMA-SK` 聚合；预训练阶段开启 `pretrain_mode=True` 与 `mask_ratio=0.5`。
2. **两阶段训练流水线（`pretrain_FlowFormer_maemask.py` & `train_FlowFormer.py`）**：预训练脚本读取 `pretrain_maemask_datasets` 输出的 `(image1, image2, mask)` 并在无光流监督下计算成本体重建损失；微调阶段由 `run_train.sh` 依次运行 `chairs` → `things` → `sintel` → `kitti`，以 `nn.DataParallel(build_flowformer(cfg))` 和 `sequence_loss`（或 `sequence_loss_smooth`）配合 `AdamW` + `OneCycleLR` 优化。
3. **分块滑窗评估与 CUDA 扩展（`evaluate_FlowFormer_tile.py` & `alt_cuda_corr/`）**：高分辨率测试图像按 `TRAIN_SIZE = [432, 960]` 与 `compute_grid_indices` 切块，经高斯加权融合（`compute_weight`）消除块边界拼接伪影；`alt_cuda_corr/` 通过 `CUDAExtension`（`correlation.cpp` + `correlation_kernel.cu`）提供备选 CUDA 局部相关性算子。

### 项目流程

```mermaid
flowchart LR
    YT["YouTubeVOS 无标注视频帧"] --> Pretrain["pretrain_FlowFormer_maemask.py (mask_ratio=0.5)"]
    Pretrain --> CkptPre["预训练 PerCostFormer3 权重"]
    Sup["监督数据集 (Chairs / Things / Sintel / KITTI)"] --> Finetune["run_train.sh → train_FlowFormer.py"]
    CkptPre --> Finetune
    Finetune --> CkptFin["各阶段微调检查点 (.pth)"]
    CkptFin --> Eval["evaluate_FlowFormer_tile.py (432x960 分块滑窗 + 高斯融合)"]
    Eval --> Out["验证 EPE 指标 / 提交文件 / 可视化"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "脚本入口 (train_FlowFormer.py / evaluate_FlowFormer_tile.py)"
    participant Cfg as "YACS 配置 (configs/sintel.py / submissions.py)"
    participant Data as "数据加载 (core/datasets.py)"
    participant Model as "模型构建 (build_flowformer / PerCostFormer3)"
    participant Loss as "损失与评估 (sequence_loss / compute_weight)"

    CLI->>Cfg: "加载对应阶段 get_cfg() 并调用 process_cfg"
    CLI->>Model: "build_flowformer(cfg) 并可选加载 restore_ckpt"
    alt "微调训练模式 (train_FlowFormer.py)"
        CLI->>Data: "fetch_dataloader 读取图像对与光流真值"
        loop "迭代训练步直到 num_steps"
            Data-->>Model: "输入 image1, image2 前向预测多层光流序列"
            Model->>Loss: "sequence_loss 计算加权光流回归损失并反向传播"
        end
    else "分块滑窗评测模式 (evaluate_FlowFormer_tile.py)"
        CLI->>Data: "读取 Sintel/KITTI 验证图像对"
        CLI->>CLI: "compute_grid_indices 切分 [432, 960] 图像块"
        CLI->>Model: "逐块推理光流场并由 compute_weight 高斯融合"
        Model-->>CLI: "汇总全图光流并统计 EPE"
    end
```

图依据：基于提交 `c33de90` 下的 `README.md`、`pretrain_FlowFormer_maemask.py`、`train_FlowFormer.py`、`evaluate_FlowFormer_tile.py` 与 `configs/default.py` 整理。

## 工程实践

- **环境版本说明**：README 给出的原始实验环境为 PyTorch `1.6.0` + CUDA `10.1` + `timm==0.4.12` + `yacs` + `einops` + `loguru`（高版本 PyTorch 需留意 `torch.cuda.amp.GradScaler` 与 `timm` 接口兼容性）。
- **数据集与权重路径**：`datasets.py` 默认读取 `./datasets/` 下的符号链接目录（`Sintel`、`KITTI`、`FlyingChairs_release`、`FlyingThings3D`）；`configs/` 中的 `_CN.restore_ckpt` 与 `_CN.model` 默认值为占位路径 `"logs/PATH-TO-FINAL-FILE/final"`，运行训练/评估前须替换为实际检查点路径或命令行传入 `--model`。
- **可选 CUDA 算子编译**：`alt_cuda_corr/setup.py` 使用 `torch.utils.cpp_extension.CUDAExtension` 编译 `correlation.cpp` 与 `correlation_kernel.cu`（`-O3`），若目标环境不使用替代相关性算子时亦需按 `core` 导入配置核对是否需编译。

## 局限

- 本页是对固定提交 `c33de90f35af3fac1a55de6eac58036dd8ffb3b3` 的静态源码与文档核对，未下载光流数据集/预训练权重、编译 `alt_cuda_corr` 或实际运行训练评估脚本。
- README 声明本仓库采用 Apache License，但仓库根目录未提供标准 `LICENSE` 文件，且代码复用自 RAFT、GMA、timm 与 FlowFormer 等项目，商业复用前需自行核对各依赖许可边界。
- 面向高分辨率图像的分块滑窗推理（`evaluate_FlowFormer_tile.py`）需对重叠块多次前向计算，单帧实时性受滑窗次数与显卡算力制约。

## 关联页面

- [robot-visual-perception](../methods/robot-visual-perception.md)
- [visual-representation-learning](../methods/visual-representation-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/XiaoyuShi97/FlowFormerPlusPlus)
- [核对的 README](https://github.com/XiaoyuShi97/FlowFormerPlusPlus/blob/c33de90f35af3fac1a55de6eac58036dd8ffb3b3/README.md)
- [预训练入口 pretrain_FlowFormer_maemask.py](https://github.com/XiaoyuShi97/FlowFormerPlusPlus/blob/c33de90f35af3fac1a55de6eac58036dd8ffb3b3/pretrain_FlowFormer_maemask.py)
- [分块评估脚本 evaluate_FlowFormer_tile.py](https://github.com/XiaoyuShi97/FlowFormerPlusPlus/blob/c33de90f35af3fac1a55de6eac58036dd8ffb3b3/evaluate_FlowFormer_tile.py)
- [档案与版本信息](../../sources/repos/repo-xiaoyushi97-flowformerplusplus.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)

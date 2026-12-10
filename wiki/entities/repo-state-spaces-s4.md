---
type: entity
status: complete
project_id: repo-state-spaces-s4
updated: '2026-12-10'
tags:
- repo
- github
summary: state-spaces/s4 的独立仓库级详情；收录 S4/S4D/S4ND/SaShiMi/HiPPO 系列结构化状态空间序列模型实现、独立教学示例 `example.py`、Hydra+PyTorch Lightning 训练入口 `train.py` 与 CUDA Cauchy 核扩展。
code: https://github.com/state-spaces/s4
repository_owner: state-spaces
original:
- ../../sources/repos/repo-state-spaces-s4.md
sources:
- ../../sources/repos/repo-state-spaces-s4.md
related:
- ../methods/generative-world-models.md
- ../methods/robot-policy-learning.md
---

# s4 仓库详情 | state-spaces/s4

## 一句话定义

`state-spaces/s4` 是结构化状态空间序列模型（Structured State Space Sequence Models）的官方 PyTorch 参考仓库，覆盖 S4、S4D、S4ND、SaShiMi、HiPPO 与 LSSL 等多代研究实现，并提供从独立单文件示例到 Hydra 多任务训练的完整代码骨架。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| SSM | State Space Model | 通过线性时不变状态方程对长序列进行高效卷积训练与递推推理的序列建模架构 |
| S4 | Structured State Spaces for Sequences | 基于 HiPPO 正交多项式投影与对角加低秩参数化的长程序列模型 |
| S4D | Diagonal State Spaces | S4 的纯对角矩阵简化变体（在 `models/s4/s4d.py` 中提供独立最小实现） |
| CUDA | Compute Unified Device Architecture | 用于加速 `extensions/kernels/` 中 Cauchy 核前向/反向计算的 NVIDIA GPU 编程扩展 |

## 为什么重要

在世界模型、长时序状态估计与音频/图像序列建模中，状态空间模型以近线性复杂度替代或补充自注意力机制。按仓库实体归档 `state-spaces/s4`，能够区分轻量可嵌入项目的主干层（`models/s4/`）与实验全量框架（`src/` + `train.py`），避免在复用 S4/S4D 层时被复杂的 Hydra 注册表配置和可选 CUDA 编译依赖混淆。

## 核心机制与资料入口

根据提交 `e757cef5` 的源码与配置核对，仓库提供两条明确的使用路径以及配套加速核：

1. **轻量独立层与单文件训练入口（`example.py` + `models/s4/`）**：`example.py` 直接引入 `models.s4.s4.S4Block` 或独立对角版本 `models.s4.s4d.S4D` 构建 `S4Model`（线性编码器 → `n_layers` 残差规范化 S4 块 → 均值池化 → 线性分类头），并在 Sequential CIFAR10 / MNIST 上通过 `setup_optimizer` 为带有 `_optim` 属性的状态空间参数（`A, B, C, dt`）单独配置较低学习率与零权重衰减。
2. **完整科研框架（`train.py` + `configs/` + `src/`）**：`train.py` 使用 `@hydra.main(config_path="configs", config_name="config.yaml")` 解析配置，调用 `preemption_setup(config)` 处理断点恢复，再通过 `create_trainer(config)` 实例化 PyTorch Lightning `Trainer` 与 `SequenceLightningModule(config)` 执行训练、验证与测试（`python -m train pipeline=mnist model=s4`）；`checkpoints/evaluate.py` 则用于加载预训练权重开展评测或生成推理。
3. **Cauchy 核加速与回退机制（`extensions/kernels/setup.py`）**：核心频域/核函数求值支持通过 `extensions/kernels/` 编译 `structured_kernels` CUDA 扩展（包含 `cauchy.cpp` 与 `cauchy_cuda.cu`），未编译该扩展时亦可自动回退至 PyKeOps 或纯 PyTorch 的 `cauchy_naive` / `log_vandermonde_naive` 实现。

### 项目流程

```mermaid
flowchart LR
    A["独立应用入口 (example.py)"] --> B["核心 SSM 层 (models/s4/s4.py & s4d.py)"]
    C["完整实验框架 (train.py / Hydra)"] --> D["Lightning 模块 (SequenceLightningModule)"]
    D --> B
    B --> E["Cauchy 核求解 (structured_kernels CUDA / PyKeOps / Naive)"]
    D --> F["模型评测与生成 (checkpoints/evaluate.py)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    actor User as "用户 (CLI)"
    participant Train as "Hydra 入口 (train.py)"
    participant Module as "SequenceLightningModule"
    participant Trainer as "PyTorch Lightning Trainer"
    participant Example as "独立示例 (example.py)"
    participant Layer as "S4/S4D 层 (models/s4/)"

    alt "完整训练框架模式 (python -m train)"
        User->>Train: "传入 pipeline 与 model 等 Hydra 覆写参数"
        Train->>Train: "preemption_setup(config) 检查断点"
        Train->>Trainer: "create_trainer(config) 构建回调与 DDP 策略"
        Train->>Module: "实例化 SequenceLightningModule(config)"
        Trainer->>Module: "trainer.fit(model) 执行训练与验证循环"
        Module->>Layer: "调用 S4/S4D 卷积与状态更新"
    else "独立脚本模式 (python -m example)"
        User->>Example: "指定 --dataset / --d_model / --n_layers"
        Example->>Layer: "构建 S4Model 并调用 S4D(d_model, transposed=True)"
        Example->>Example: "setup_optimizer 为 _optim 参数单独分组"
        Example->>Layer: "遍历 epoch 执行 train() 与 eval()"
    end
```

图依据：`train.py`（`main`、`preemption_setup`、`create_trainer`、`train`、`SequenceLightningModule`）、`example.py`（`S4Model`、`setup_optimizer`、`train`、`eval`）、`extensions/kernels/setup.py`。

## 工程实践

- **依赖与环境锁定**：`requirements.txt` 固定 `pytorch-lightning==2.0.4`，并包含 `hydra-core`、`omegaconf`、`einops`、`rich`、`wandb`、`torchtext`、`datasets`、`opt_einsum` 等依赖；若仅提取 `models/s4/s4d.py` 嵌入自有代码，则无需引入整个 Hydra/Lightning 依赖树。
- **参数组特殊学习率**：如 `example.py` 中 `setup_optimizer` 所示，S4 层的参数（带有 `_optim` 字典）通常需要不同于普通线性层的学习率（例如 `min(0.001, args.lr)`）与无权重衰减设定，迁移时应同步保留该优化器分组逻辑。
- **扩展编译可选性**：在 `extensions/kernels/` 下运行 `python setup.py install` 可编译 CUDA `structured_kernels`，但在无编译环境或 CPU/PyKeOps 环境下仍可运行朴素实现作为兼容路径。

## 局限

本文档是对提交 `e757cef5`（完整哈希 `e757cef57d89e448c413de7325ed5601aceaac13`）的静态核对记录，而非运行或基准测试报告；本次核对未实际安装 PyTorch Lightning 依赖、编译 `structured_kernels` CUDA 扩展或复现长序列基准精度，亦不构成法律层面的许可审计结论。仓库根目录 `LICENSE` 标注为 Apache-2.0。

## 关联页面

- [generative-world-models](../methods/generative-world-models.md)
- [robot-policy-learning](../methods/robot-policy-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/state-spaces/s4)
- [核对的 README](https://github.com/state-spaces/s4/blob/e757cef57d89e448c413de7325ed5601aceaac13/README.md)
- [train.py](https://github.com/state-spaces/s4/blob/e757cef57d89e448c413de7325ed5601aceaac13/train.py)
- [example.py](https://github.com/state-spaces/s4/blob/e757cef57d89e448c413de7325ed5601aceaac13/example.py)
- [extensions/kernels/setup.py](https://github.com/state-spaces/s4/blob/e757cef57d89e448c413de7325ed5601aceaac13/extensions/kernels/setup.py)
- [档案与版本信息](../../sources/repos/repo-state-spaces-s4.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)

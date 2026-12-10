---
type: entity
status: complete
project_id: repo-tsinghua-mars-lab-statetransformer
updated: '2026-12-10'
tags:
- repo
- github
summary: Tsinghua-MARS-Lab/StateTransformer 的独立仓库级详情；实现自动驾驶运动规划模型 StateTransformer-2 (STR2 / `transformer4planning`)，涵盖 ViT 栅格编码、MoE 因果 Transformer、NuPlan 数据管道、分布式训练 `runner.py` 与闭环仿真规划器接口。
code: https://github.com/Tsinghua-MARS-Lab/StateTransformer
repository_owner: Tsinghua-MARS-Lab
original:
- ../../sources/repos/repo-tsinghua-mars-lab-statetransformer.md
sources:
- ../../sources/repos/repo-tsinghua-mars-lab-statetransformer.md
related:
- ../methods/reinforcement-learning.md
- ../methods/policy-optimization.md
---

# StateTransformer 仓库详情 | Tsinghua-MARS-Lab/StateTransformer

## 一句话定义

`Tsinghua-MARS-Lab/StateTransformer` 是面向自动驾驶运动规划的开源代码库（Python 包名 `transformer4planning`），实现 StateTransformer-2（STR2，arXiv:2410.15774）的 ViT 栅格编码器、专家混合（MoE）自回归主干及 NuPlan 训练与闭环仿真流水线。这里按独立研究仓库归档，不把其规划模块直接视为独立车载安全驾驶系统。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| STR2 | StateTransformer-2 | 本仓库对应的核心多模态/专家混合自回归运动规划架构 |
| MoE | Mixture of Experts | 通过路由机制平衡多模态轨迹分布与显式奖励的稀疏激活 Transformer 层 |
| ViT | Vision Transformer | 仓库默认用于编码 34 通道环境栅格表征的视觉编码器选项 |
| NuPlan | NuPlan Autonomous Driving Benchmark | 仓库主要依托的开环与反应式/非反应式闭环规划仿真基准平台 |

## 为什么重要

数据驱动运动规划在复杂交互场景下常受限于模态坍塌与手工奖励平衡问题。`Tsinghua-MARS-Lab/StateTransformer` 验证了可扩展 Decoder-only + MoE 因果 Transformer 架构（`mixtral-small` 至 `mixtral-6b-deep`）在规模化轨迹规划中的可训练性，并给出从 NuPlan `.db` 抽取 `.pkl`/`.arrow` 缓存到 `nuplan-devkit` `AbstractPlanner` 闭环部署的完整工程实现。

## 核心机制与资料入口

根据提交 `b82f9bcf` 下的核心源码与说明文档，系统围绕 `transformer4planning` 包组织为四条链路：

1. **数据预处理管线（`generation.py`）**：将 NuPlan 原始 `.db` 场景分三步转换为 agent `.pkl` 字典、筛选后的 Hugging Face Arrow `.arrow` 索引以及地图 `.pickle` 缓存，以减少磁盘占用并加快读取。
2. **模型与主干定义（`transformer4planning/models/backbone/str_base.py`）**：`STR`（继承 `PreTrainedModel`）通过 `build_encoder()` 支持 NuPlan 栅格编码（`NuplanRasterizeEncoder` / `NuplanRasterizeAutoRegressiveEncoder`）与矢量编码（`PDMEncoder`、`WaymoVectorizeEncoder`）；通过 `build_decoder()` 组合 `ProposalDecoderCLS` / `ClusterTrajTokenizer`、关键点解码器（支持 `diffusion`、`linear`、`mlp`）与 `TrajectoryDecoder`，并支持 MoE router logits 的 z-loss 平衡。
3. **分布式训练与评估入口（`runner.py` & `run.sh`）**：通过 `HfArgumentParser` 解析模型/数据/配置/训练四组 dataclass，调用 `load_dataset` 载入磁盘 Arrow 分片，构建 `build_models` 与 `PlanningTrainer` 执行训练（`--do_train`）、评估（`--do_eval`）和错例分析（`--do_predict` + `trainer.analyze`）。
4. **闭环仿真接入（`run_nuplan_simulation.py` & `nuplan_simulation/planner.py`）**：通过 Hydra 组装 `nuplan-devkit` 仿真配置（支持 `open_loop_boxes`、`closed_loop_nonreactive_agents`、`closed_loop_reactive_agents`），加载 `Planner(AbstractPlanner)` 调用模型生成规划轨迹。

### 项目流程

```mermaid
flowchart LR
    A["NuPlan 原始数据 (.db + maps)"] --> B["预处理缓存 (generation.py -> .pkl / .arrow)"]
    B --> C["分布式训练 (run.sh -> runner.py / PlanningTrainer)"]
    C --> D["STR2 模型 (ViT 编码器 + MoE 因果主干 + 轨迹/扩散头)"]
    D --> E["NuPlan 闭环评测 (run_nuplan_simulation.py / planner.py)"]
    E --> F["NuBoard 可视化 (run_nuplan_nuboard.py)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    actor User as "用户 / 脚本 (run.sh)"
    participant Runner as "训练入口 (runner.py)"
    participant Model as "STR 主干 (str_base.py)"
    participant Trainer as "PlanningTrainer"
    participant SimEntry as "仿真入口 (run_nuplan_simulation.py)"
    participant Planner as "NuPlan 规划器 (planner.py)"

    User->>Runner: "torchrun 启动并传入 --model_name 与 --saved_dataset_folder"
    Runner->>Runner: "load_dataset 加载 .arrow 分片与配置 dataclass"
    Runner->>Model: "build_models 初始化 encoder / MoE / key_points 与 traj_decoder"
    Runner->>Trainer: "trainer.train() 与 trainer.evaluate() 执行多卡训练与评测"
    User->>SimEntry: "指定 --model-path、--challenge 与 --split"
    SimEntry->>SimEntry: "parse_hydra_config 组装 nuplan-devkit 仿真配置"
    SimEntry->>Planner: "build_planners 构建 STR 闭环 Planner 实例"
    Planner->>Model: "前向推理生成未来自车规划轨迹并回传仿真器"
```

图依据：`runner.py`（`main`、`load_dataset`、`PlanningTrainer`）、`transformer4planning/models/backbone/str_base.py`（`STR`、`build_encoder`、`build_decoder`、`forward`）、`run_nuplan_simulation.py`、`nuplan_simulation/planner.py`。

## 工程实践

- **数据可访问性边界**：README 明确说明 Li Auto 数据集归理想汽车所有、当前不公开提供，外部复现应使用官方提供的 NuPlan 预处理压缩包或自备 NuPlan v1.1 原始 `.db` 按 `generation.py` 生成缓存。
- **许可元数据差异**：GitHub 仓库根目录未检索到独立 `LICENSE` 文件（API `license` 为 `None`），但 `setup.py` 元数据字段显式填写为 `license="MIT"`，商业或二次分发使用前建议与作者团队确认条款。
- **历史版本追溯**：README 指出前代工作 StateTransformer（arXiv:2310.19620）代码保存在同一仓库 `main` 分支的历史提交 `61922dc889bdafe04340b4e363e151a771fe1729`；另 `run_nuplan_simulation.py` 中默认数据/地图路径包含集群硬编码路径，运行需显式覆盖 `--nuplan_data_path` 与 `--nuplan_map_path`。

## 局限

本文档是对提交 `b82f9bcf`（完整哈希 `b82f9bcf5c9056d0fc5afe9da3350d9bd1c5a9c5`）的静态核对记录，而非运行或基准测试报告；本次核对未安装 `nuplan-devkit`、FlashAttention-2 依赖、下载 Hugging Face 权重或复现闭环仿真分数，亦不构成法律层面的许可审计结论。

## 关联页面

- [reinforcement-learning](../methods/reinforcement-learning.md)
- [policy-optimization](../methods/policy-optimization.md)

## 参考来源

- [上游 GitHub](https://github.com/Tsinghua-MARS-Lab/StateTransformer)
- [核对的 README](https://github.com/Tsinghua-MARS-Lab/StateTransformer/blob/b82f9bcf5c9056d0fc5afe9da3350d9bd1c5a9c5/README.md)
- [runner.py](https://github.com/Tsinghua-MARS-Lab/StateTransformer/blob/b82f9bcf5c9056d0fc5afe9da3350d9bd1c5a9c5/runner.py)
- [transformer4planning/models/backbone/str_base.py](https://github.com/Tsinghua-MARS-Lab/StateTransformer/blob/b82f9bcf5c9056d0fc5afe9da3350d9bd1c5a9c5/transformer4planning/models/backbone/str_base.py)
- [run_nuplan_simulation.py](https://github.com/Tsinghua-MARS-Lab/StateTransformer/blob/b82f9bcf5c9056d0fc5afe9da3350d9bd1c5a9c5/run_nuplan_simulation.py)
- [档案与版本信息](../../sources/repos/repo-tsinghua-mars-lab-statetransformer.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)

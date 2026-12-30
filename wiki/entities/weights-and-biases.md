---
type: entity
tags: [software, experiment-tracking, mlops, pytorch, reinforcement-learning, collaboration, weights-and-biases]
status: complete
updated: 2026-12-30
related:
  - ./tensorboard.md
  - ../comparisons/wandb-vs-tensorboard.md
  - ./mjlab.md
  - ./holosoma.md
  - ./amp-mjlab.md
  - ../queries/robot-policy-debug-playbook.md
  - ../methods/reinforcement-learning.md
sources:
  - ../../sources/sites/weights-and-biases.md
summary: "Weights & Biases（W&B）用于追踪训练 run、管理版本化制品和团队协作。部署可选 Forge 托管、Dedicated Cloud 或 Self-Managed，也可以先本地记录再同步。"
original: ../../sources/sites/weights-and-biases.md
---

# Weights & Biases（W&B）

**Weights & Biases** 是 CoreWeave Forge 体系内的实验追踪、制品管理和团队协作平台。在机器人学习中用来对比 run、回看 rollout 视频和共享带版本的权重。

## 一句话定义

使用 `wandb.init` 建立 run，记录训练配置、指标和媒体，再把模型文件加入 Artifacts，以便在团队项目中查到是哪个 run 生成了该版本。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| W&B | Weights & Biases | 本页所述实验追踪与 AI 开发平台 |
| RL | Reinforcement Learning | 人形/足式策略训练的主要使用场景 |
| SDK | Software Development Kit | `wandb` Python 包与框架 logger 集成 |
| HF | Hugging Face | Transformers `Trainer` 可通过 `report_to="wandb"` 对接 |
| ONNX | Open Neural Network Exchange | 常见导出格式，Holosoma 等可自动上传为 Artifact |
| API | Application Programming Interface | REST/GraphQL 与 CLI 访问 run 与制品 |
| SaaS | Software as a Service | 默认多租户云端托管模式 |
| GPU | Graphics Processing Unit | 分布式训练 run 的算力与日志聚合单元 |

## 为什么重要

- **协作成本**：单机 TensorBoard 适合个人 debug；当实验室多台机器并行 sweep 时，W&B 的 **run 表格、超参并行坐标、Reports** 能避免「谁的 `logs/` 在哪台服务器」的混乱。
- **制品链路**：以 [Holosoma](./holosoma.md) 为例，推理 README 的 `--task.model-path` 支持 run 里的 `wandb://` ONNX 入口。跨 run 发布用版本化 Artifacts 管理来源。
- **与本库栈对齐**：mjlab、Holosoma、gr00t_visual_sim2real、leggedrobotics RWM-Lite 等均文档化 W&B 集成；MimicKit 与 rsl_rl 系框架常提供 `logger_type="wandb"` 开关。

## 核心结构 / 机制

### 训练追踪（Models 模块）

典型最小流程：

```python
import wandb

run = wandb.init(project="humanoid-amp", config={"lr": 3e-4, "num_envs": 4096})
for step, metrics in enumerate(training_loop):
    run.log(metrics, step=step)
artifact = wandb.Artifact("policy", type="model")
artifact.add_file("policy.onnx")
run.log_artifact(artifact)
run.finish()
```

| 概念 | 作用 |
|------|------|
| **Project / Run** | 实验命名空间；每次训练启动一个 run |
| **config** | 超参与环境 YAML 快照，便于 diff |
| **log** | 标量、图像、视频、直方图 |
| **watch** | 自动记录梯度与参数（PyTorch） |
| **Artifacts** | 版本化模型、数据集、ONNX；支持 lineage |

### 框架集成（机器人常见）

| 框架 | 集成方式 |
|------|----------|
| PyTorch 原生 | `wandb.init` + `run.log` |
| Lightning | `WandbLogger(project=...)` |
| Hugging Face | `TrainingArguments(report_to="wandb")` |
| 本库 RL 仓 | 环境/训练脚本 `logger:wandb` 或 `logger_type="wandb"`（如 Holosoma、MimicKit） |

### 部署与团队协作

W&B 部署文档列出 Forge 托管、Dedicated Cloud 独立托管与 W&B Self-Managed。定价页列 Free、Pro、Enterprise，具体存储、席位、项目权限与部署可用性以所用计划的功能表为准。团队访问取决于团队角色和项目可见性。

### 流程总览（训练 → 共享 → 部署）

```mermaid
flowchart LR
  TRAIN["多卡 RL 训练\nwandb.log"]
  CFG["run.config\n超参快照"]
  ART["Artifacts\ncheckpoint / ONNX"]
  TEAM["团队 Reports\n对比 run"]
  EVAL["eval.py\n--wandb-run-path"]
  TRAIN --> CFG
  TRAIN --> ART
  CFG --> TEAM
  ART --> EVAL
```

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

### 源码运行时序图

**不适用**：W&B 为商业 MLOps 实验追踪服务平台（页面重点梳理平台概念与产品定位，未附单一自包含模型运行时仓）。

## 常见误区或局限

- **不是真机调试 GUI**：W&B 记录的是 **训练/离线评估** 指标；真机 obs/action 时序对比仍用 [PlotJuggler](./plotjuggler.md) 或 rerun（见 [调试 Playbook](../queries/robot-policy-debug-playbook.md)）。
- **离线训练**：设置 `WANDB_MODE=offline` 保存本地 run。具备相应网络与访问权限后运行 `wandb sync`。需要当场读曲线时可同时写 TensorBoard event。
- **与 TensorBoard 二选一？** 多数框架可 **同时写 TB event 与 wandb**；详见 [W&B vs TensorBoard](../comparisons/wandb-vs-tensorboard.md)。
- **日志成本**：高频 scalar + 大视频会占存储配额；rollout 视频宜设 `video_interval`。

## 与其他页面的关系

- [TensorBoard](./tensorboard.md) — 本地离线标量/loss 仪表盘；AMP_mjlab 以 TB tag 为收敛判据
- [W&B vs TensorBoard](../comparisons/wandb-vs-tensorboard.md) — 训练期监控选型
- [mjlab](./mjlab.md)、[Holosoma](./holosoma.md) — 内置 W&B 的 RL 框架
- [AMP_mjlab](./amp-mjlab.md) — 以 TensorBoard 为主，可与 W&B 对照
- [强化学习](../methods/reinforcement-learning.md) — 实验对比是学习范式工程化的一部分
- [RL 策略真机调试 Playbook](../queries/robot-policy-debug-playbook.md) — 训练监控 vs 部署 log 工具分工

## 推荐继续阅读

- [W&B 官方文档](https://docs.coreweave.com/products/wandb)
- [W&B PyTorch 快速入门](https://docs.wandb.ai/quickstart)
- [Holosoma 推理 README：从 W&B 加载 ONNX](https://github.com/amazon-far/holosoma/blob/main/src/holosoma_inference/README.md#loading-onnx-checkpoints-from-wandb)

## 核心机制

Weights & Biases（W&B）用于追踪训练 run、管理版本化制品和团队协作。部署可选 Forge 托管、Dedicated Cloud 或 Self-Managed，也可以先本地记录再同步。

## 关联页面

- [策略优化](../methods/policy-optimization.md)：了解策略更新的目标与方法。

## 参考来源

2026-12-30 复核。核对 CoreWeave Forge 定价、W&B 部署、Artifacts、离线同步文档和 Holosoma 推理入口。

- [sources/sites/weights-and-biases.md](../../sources/sites/weights-and-biases.md)
- [Weights & Biases 官网](https://wandb.ai/site/)

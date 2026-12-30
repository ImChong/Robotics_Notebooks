---
type: comparison
tags: [experiment-tracking, software, mlops, reinforcement-learning, pytorch, collaboration]
status: complete
updated: 2026-12-30
related:
  - ../entities/weights-and-biases.md
  - ../entities/tensorboard.md
  - ../entities/amp-mjlab.md
  - ../entities/mjlab.md
  - ../queries/robot-policy-debug-playbook.md
  - ../methods/reinforcement-learning.md
original:
  - ../../sources/sites/weights-and-biases.md
  - ../../sources/repos/tensorboard.md
sources:
  - ../../sources/sites/weights-and-biases.md
  - ../../sources/repos/tensorboard.md
summary: "TensorBoard 读取本地 event 文件用于训练诊断。W&B 提供 run 协作、版本化制品和离线回传，可按数据边界与团队工作流组合使用。"
---

# Weights & Biases vs TensorBoard（训练实验监控选型）

## 一句话定义

在机器人强化学习工程里，**TensorBoard** 与 **Weights & Biases（W&B）** 都回答「训练进行得怎样」，但默认假设不同：前者是 **本机 event 文件 + 浏览器**，后者是 **云端（或企业私有）项目 + 团队可见的 run 与制品**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| W&B | Weights & Biases | 云端实验追踪与 Artifacts 平台 |
| TB | TensorBoard | 本地 event 可视化套件 |
| RL | Reinforcement Learning | 两工具最主要的使用场景 |
| PPO | Proximal Policy Optimization | 常见 loss 曲线来源 |
| ONNX | Open Neural Network Exchange | W&B Artifacts 常托管的部署格式 |
| SaaS | Software as a Service | W&B 默认托管模式 |
| GPU | Graphics Processing Unit | 多卡训练时的日志汇聚需求 |
| HPC | High Performance Computing | 内网集群常优先 TB + 端口转发 |

## 为什么重要

- 机器人 RL 训练期监控选型：TensorBoard 本地离线、零账号、与 rsl_rl 标量命名深度绑定；W&B 云端协作、Artifacts 与视频日志，适合多机 sweep 与 checkpoint 共享。二者常并行而非互斥。

## 核心原理：核心特性对比

| 维度 | TensorBoard | Weights & Biases |
|------|-------------|------------------|
| **部署** | 本地 `tensorboard --logdir` | Forge 托管、Dedicated Cloud 或 Self-Managed |
| **账号 / 网络** | 本地读取 event 文件无需第三方账号 | 离线记录可在训练机完成，在线同步与查询需要服务访问权限 |
| **数据落盘** | `events.out.tfevents.*` 在训练机 | `WANDB_MODE=offline` 保存本地 run，可用 `wandb sync` 回传 |
| **标量曲线** | 强；Scalars / HPARAMS | 强；表格 + 并行坐标 + Reports |
| **分项 reward / loss** | 按训练框架写入的 tag 查看，例见 [AMP_mjlab](../entities/amp-mjlab.md) | 由训练框架的 logger 或 SDK 决定指标键 |
| **模型 / checkpoint** | 不原生版本化；文件在 `logs/` | **Artifacts** 版本化与 lineage |
| **视频 / 媒体** | 支持 image/audio；RL rollout 视频较少用 | 常用 `wandb.log({"video": ...})` |
| **团队协作** | 共用 event 日志目录 | 按团队角色和项目可见性访问 run，可使用 Reports |
| **真机调试** | 不负责 | 不负责（均见 [PlotJuggler](../entities/plotjuggler.md)） |
| **许可 / 成本** | Apache 2.0 开源 | Forge 定价列 Free、Pro、Enterprise，存储与部署选项按计划确认 |

## 如何选型？

### 何时优先 TensorBoard？

1. **单机 / 小团队快速迭代**：个人工作站或单节点 A100，`logs/rsl_rl` 即可判断 `mean_reward` 是否出现 Recovery Jump。
2. **内网 / 保密环境**：无法或将出站流量限制在防火墙内；README 明确 **offline-first**。
3. **阅读本库既有判据**：AMP_mjlab、BeyondMimic 等页以 **TB tag 命名空间** 写成文档案；照表读曲线成本最低。
4. **HPC 登录节点**：`ssh -L 6006:localhost:6006` 转发即可，无需第三方服务。

### 何时优先 Weights & Biases？

1. **多机并行 sweep**：需要一张表对比数十个 run 的超参与最终 reward。
2. **跨成员共享 checkpoint**：用 Artifacts 记录权重版本和源 run。Holosoma 可通过其推理入口加载授权 run 中的 ONNX。
3. **rollout 视频留档**：排查「reward 升但步态怪」时，视频与标量同页回顾。
4. **组织已采购 W&B 企业版**：合规、权限与私有 Registry 已就绪。

### 常见实践：两者并行

许多训练脚本提供 **双 logger** 或环境变量切换（如 MimicKit `logger_type` 为 `"tb"` / `"wandb"`）：

- **TB**：开发者本机实时盯 `Loss/amp_policy_pred` 与 `Episode_Reward/*`。
- **W&B**：夜间长 run 自动上传，次日团队 Review Reports。

不必强行二选一，除非存储或合规约束只允许一种出口。

## 与本库实体的工作流挂接

```mermaid
flowchart TB
  subgraph train["训练期"]
    RSL["rsl_rl / mjlab 训练"]
    TB["TensorBoard\nevents 本地"]
    WB["W&B run\n可选云端"]
    RSL --> TB
    RSL --> WB
  end
  subgraph decide["判断"]
    CURVE["标量 / loss 收敛？"]
    VID["rollout 视频？"]
    CURVE --> TB
    VID --> WB
  end
  subgraph deploy["部署期"]
    PJ["PlotJuggler\n真机 rosbag"]
  end
  train --> decide
  decide --> deploy
```

## 工程实践与复用建议

- **使用与检索入口：** 对照本页核心机制与关联实体节点，在实际工程与实验复现中按对应具体项目与源码入口核对参数与接口边界。

## 局限与风险

- **适用边界：** 本页归纳受限于所引用原始论文、文档或开源仓库在入库时点披露的实验范围与实现公开度，跨任务/跨平台外推需补充独立验证。

## 关联页面

- [TensorBoard 实体页](../entities/tensorboard.md)
- [Weights & Biases 实体页](../entities/weights-and-biases.md)
- [AMP_mjlab](../entities/amp-mjlab.md) — TB 曲线判据
- [mjlab](../entities/mjlab.md) — W&B 集成
- [RL 策略真机调试 Playbook](../queries/robot-policy-debug-playbook.md) — 训练监控 vs 部署 log
- [强化学习](../methods/reinforcement-learning.md)

## 推荐继续阅读

- [TensorBoard 官方文档](https://www.tensorflow.org/tensorboard)
- [W&B 部署选项与访问边界](https://docs.coreweave.com/products/wandb/platform/hosting)

## 参考来源

2026-12-30 复核。核对 TensorBoard 官方指南与 W&B 的部署、计划、制品和同步文档，并用 Holosoma 官方推理入口确认工程示例。

- [sources/sites/weights-and-biases.md](../../sources/sites/weights-and-biases.md)
- [sources/repos/tensorboard.md](../../sources/repos/tensorboard.md)

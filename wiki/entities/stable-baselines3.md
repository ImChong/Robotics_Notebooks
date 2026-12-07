---
type: entity
tags: [sim2real, tooling, deployment, hmi-opensource-table, repo, linux-foundation]
status: complete
updated: 2026-12-07
summary: "Stable-Baselines3：提供经过测试的常用深度强化学习算法、Gymnasium接口和标准化训练API，便于快速建立非机器人专用对照；在人形项目中更适合验证算法假设和小规模环境，而非替代专用并行训练栈。"
related:
  - ../concepts/sim2real.md
  - ../concepts/rl-runner.md
  - ../entities/isaac-lab.md
  - ../concepts/cartpole.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/hmi-opensource-projects-coverage.md
sources:
  - ../../sources/personal/rl_runner_types.md
  - ../../sources/repos/stable-baselines3.md
  - ../../sources/repos/humanoid-motion-intelligence.md
original:
  - ../../sources/repos/stable-baselines3.md
---

# Stable-Baselines3

[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) 收录于具身智能研究室 [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md) 的「工程与实机部署」分组，是本库为该入口建立的独立详情节点。

## 一句话定义

提供经过测试的常用深度强化学习算法、Gymnasium接口和标准化训练API，便于快速建立非机器人专用对照；在人形项目中更适合验证算法假设和小规模环境，而非替代专用并行训练栈。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真到真机部署主线 |
| RL | Reinforcement Learning | 训练与评测常用框架 |
| API | Application Programming Interface | 仿真/中间件编程接口 |
| SDK | Software Development Kit | 真机与工具链开发套件 |

## 为什么重要

- **主表工程定位清晰**：该条目被放在「工程与实机部署」下，说明它服务的是这条人形运动智能问题链上的具体环节，而不是泛泛的链接收藏。
- **可对照开源边界**：主表已概括其可复现范围（训练/推理/部署或仅方法页）；选型时应先读本页「开源状态」，再回官方 README / 项目页核对许可证与平台支持。
- **便于知识库交叉引用**：独立节点让路线图、对比页与 ingest 日志可以稳定链接，避免只在策展列表里「点名」却无法下钻。

## 核心原理

### 在技术路线中的位置

| 字段 | 内容 |
|------|------|
| 主表分组 | 工程与实机部署 |
| 官方入口 | https://github.com/DLR-RM/stable-baselines3 |
| 开源状态（据主表） | 已开源（以官方仓库 README 为准） |

主表给出的技术定位可压缩为：

> 提供经过测试的常用深度强化学习算法、Gymnasium接口和标准化训练API，便于快速建立非机器人专用对照；在人形项目中更适合验证算法假设和小规模环境，而非替代专用并行训练栈。

阅读时建议抓住三点：**(1) 输入是什么数据或观测；(2) 输出是参考轨迹、策略、数据还是中间件能力；(3) 公开材料能否支撑训练/部署复现。**

### 流程直觉（对照主表叙事）

```mermaid
flowchart LR
  A["上游数据 / 观测 / 配置"] --> B["Stable-Baselines3"]
  B --> C["下游策略 / 部署 / 评测"]
```

具体模块边界以官方文档为准；本页不替代 README。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as PPO.learn
  participant B as OnPolicyAlgorithm
  participant C as VecEnv
  participant D as RolloutBuffer
  participant E as PPO.train
  A->>B: 进入共享训练循环
  B->>C: 采集观测、动作与奖励
  B->>D: 保存 rollout 并计算优势
  B->>E: 调用 PPO 参数更新
  E->>D: 遍历采样批次
  E->>E: 更新 actor 与 critic
```

以 Stable-Baselines3 自带 PPO 为例。

> 核对依据（2026-12-07）：[`DLR-RM/stable-baselines3@95a40163`](https://github.com/DLR-RM/stable-baselines3/tree/95a40163c78037363c0390263869236a85814dc8) 的 [`README.md`](https://github.com/DLR-RM/stable-baselines3/blob/95a40163c78037363c0390263869236a85814dc8/README.md)、[`stable_baselines3/ppo/ppo.py`](https://github.com/DLR-RM/stable-baselines3/blob/95a40163c78037363c0390263869236a85814dc8/stable_baselines3/ppo/ppo.py)、[`stable_baselines3/common/on_policy_algorithm.py`](https://github.com/DLR-RM/stable-baselines3/blob/95a40163c78037363c0390263869236a85814dc8/stable_baselines3/common/on_policy_algorithm.py)。

## 工程实践

先用官方 README 的 CartPole/PPO 示例验证环境与训练，再用 `check_env` 检查自定义 Gymnasium 环境。对照实验固定环境版本、观测与动作空间、随机种子和评估回合数；环境若使用 VecNormalize，应保存训练统计量并在评估时冻结更新。

SB3 的 VecEnv 和 Gymnasium 原生 API 不同：`step` 返回 `obs, rewards, dones, infos`。回合结束会自动重置，原回合最后观测应取 `infos[i]["terminal_observation"]`，不可用重置后的观测做 bootstrap。循环式 PPO、动作掩码 PPO 在 SB3-Contrib；不要把外部扩展当作核心包功能。

## 局限与风险

- **主表是策展摘要**：细节、指标与许可以一手来源为准；本页只做知识库节点与导航。
- **开源状态可能变化**：标为待发布的项目后续可能放码；已开源仓库也可能拆分或迁移路径。
- **不要与同名论文页混淆**：若本库另有 `paper-*` 深读页，以论文页承载方法细节，本实体页侧重工程入口与选型。

## 关联页面

- [sim2real](../concepts/sim2real.md)
- [RL Runner（训练循环编排）](../concepts/rl-runner.md) — SB3 把循环藏在 `algorithm.learn()`，与 rsl_rl `OnPolicyRunner` 对照
- [isaac-lab](../entities/isaac-lab.md)
- [Cartpole 问题](../concepts/cartpole.md) — SB3 默认对接的 Gymnasium `CartPole-v1` 教学基准
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [开源主表覆盖索引](../queries/hmi-opensource-projects-coverage.md)
- [PPO（Proximal Policy Optimization）](../methods/ppo.md) — 从标准训练 API 下钻到 PPO 的裁剪目标与 on-policy 采样约束。
- [SAC（Soft Actor-Critic）](../methods/sac.md) — 与 PPO 对照时，核对离策略回放、熵正则和连续动作设置。

## 参考来源

- [Stable-Baselines3 来源归档](../../sources/repos/stable-baselines3.md)
- [Humanoid Motion Intelligence 仓库归档](../../sources/repos/humanoid-motion-intelligence.md)
- [开源项目主表（上游）](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)

## 推荐继续阅读

- [官方入口](https://github.com/DLR-RM/stable-baselines3)
- [Humanoid Motion Intelligence 知识库实体页](./humanoid-motion-intelligence.md)

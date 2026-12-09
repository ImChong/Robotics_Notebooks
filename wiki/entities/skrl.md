---
type: entity
tags: [sim2real, tooling, deployment, hmi-opensource-table, repo, linux-foundation]
status: complete
updated: 2026-12-09
summary: "skrl：以统一代理、内存、模型和训练器接口覆盖PyTorch、JAX及多种仿真环境，允许在相同任务上切换PPO、SAC等算法；模块化结构便于插入自定义网络与记录器做受控比较。"
related:
  - ../concepts/sim2real.md
  - ../entities/isaac-lab.md
  - ../entities/nvidia-getting-started-isaac-lab.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/hmi-opensource-projects-coverage.md
sources:
  - ../../sources/repos/skrl.md
  - ../../sources/courses/nvidia_getting_started_isaac_lab.md
  - ../../sources/repos/humanoid-motion-intelligence.md
original:
  - ../../sources/repos/skrl.md
---

# skrl

[skrl](https://github.com/Toni-SM/skrl) 收录于具身智能研究室 [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md) 的「工程与实机部署」分组，是本库为该入口建立的独立详情节点。

## 一句话定义

以统一代理、内存、模型和训练器接口覆盖PyTorch、JAX及多种仿真环境，允许在相同任务上切换PPO、SAC等算法；模块化结构便于插入自定义网络与记录器做受控比较。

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
| 官方入口 | https://github.com/Toni-SM/skrl |
| 开源状态（据主表） | 已开源（以官方仓库 README 为准） |

主表给出的技术定位可压缩为：

> 以统一代理、内存、模型和训练器接口覆盖PyTorch、JAX及多种仿真环境，允许在相同任务上切换PPO、SAC等算法；模块化结构便于插入自定义网络与记录器做受控比较。

阅读时建议抓住三点：**(1) 输入是什么数据或观测；(2) 输出是参考轨迹、策略、数据还是中间件能力；(3) 公开材料能否支撑训练/部署复现。**

### 流程直觉（对照主表叙事）

```mermaid
flowchart LR
  A["上游数据 / 观测 / 配置"] --> B["skrl"]
  B --> C["下游策略 / 部署 / 评测"]
```

具体模块边界以官方文档为准；本页不替代 README。

## 原文核对

Runner 从已适配环境和配置构造模型、Memory、Agent 与 Trainer。run 依据 train 或 eval 交给 Trainer，同一入口不意味着不同后端使用相同张量类型。

[官方资料核对与版本](../../sources/repos/skrl.md)

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant E as 用户运行入口
  participant R as Torch Runner
  participant M as 模型、存储与 Agent
  participant T as Trainer
  participant W as 环境 wrapper
  E->>R: 提供已包装环境及配置
  R->>M: 按配置生成模型、Memory 和 Agent
  R->>T: 构建持有 Agent 和环境的 trainer
  E->>R: run 指定 train 或 eval
  R->>T: 转发到对应执行方法
  T->>W: 推进环境并收集轨迹
```

图覆盖 PyTorch Runner 的常规任务。环境适配和模型构造独立于 Trainer 的训练或评估模式。

> 核对依据（2026-12-09）：[`Toni-SM/skrl@819e8b1b`](https://github.com/Toni-SM/skrl/tree/819e8b1bcb173bec6c9d1c742278f96ab35e033d) · [`README.md`](https://github.com/Toni-SM/skrl/blob/819e8b1bcb173bec6c9d1c742278f96ab35e033d/README.md)、[`docs/source/api/utils/runner.rst`](https://github.com/Toni-SM/skrl/blob/819e8b1bcb173bec6c9d1c742278f96ab35e033d/docs/source/api/utils/runner.rst)、[`docs/source/snippets/runner.txt`](https://github.com/Toni-SM/skrl/blob/819e8b1bcb173bec6c9d1c742278f96ab35e033d/docs/source/snippets/runner.txt)、[`skrl/utils/runner/torch/runner.py`](https://github.com/Toni-SM/skrl/blob/819e8b1bcb173bec6c9d1c742278f96ab35e033d/skrl/utils/runner/torch/runner.py)。

## 工程实践

对比 PPO 与 SAC 时固定环境包装、终止掩码和评估步数，按算法分别核对缓冲区与模型配置。

1. **先核入口类型**：若是 GitHub/Gitee 仓库，从 README 的安装、训练与部署章节入手；若是项目页/论文，先确认是否已挂代码或权重。
2. **对齐本体与接口**：人形项目需核对关节顺序、控制频率、观测契约与仿真后端（Isaac / MuJoCo 等）是否与本机栈一致。
3. **按主表定位做消融**：主表强调的可分拆实验切口（例如只换重定向约束、只换部署层）应优先验证，避免一上来全链路重训。
4. **记录开源边界**：若仅有权重、Sim2Sim 或说明文档，不要假设训练管线可复现。

| 检查项 | 建议 |
|--------|------|
| 许可与星标时效 | 以官方仓库页面为准 |
| 支持机器人 / 仿真 | 读 assets 与 task 配置 |
| 真机入口 | 查找 SDK、ROS、ONNX/JIT 导出说明 |

## 局限与风险

- **主表是策展摘要**：细节、指标与许可以一手来源为准；本页只做知识库节点与导航。
- **开源状态可能变化**：标为待发布的项目后续可能放码；已开源仓库也可能拆分或迁移路径。
- **不要与同名论文页混淆**：若本库另有 `paper-*` 深读页，以论文页承载方法细节，本实体页侧重工程入口与选型。

## 关联页面

- [sim2real](../concepts/sim2real.md)
- [isaac-lab](../entities/isaac-lab.md)
- [NVIDIA Getting Started With Isaac Lab](./nvidia-getting-started-isaac-lab.md) — 官方 Cartpole / UR10 课默认 skrl PPO；Lab 3.x 注意 YAML `input: OBSERVATIONS`
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [开源主表覆盖索引](../queries/hmi-opensource-projects-coverage.md)
- [PPO（Proximal Policy Optimization）](../methods/ppo.md) — 在统一代理与训练器接口中检查 on-policy 数据收集和更新配置。
- [SAC（Soft Actor-Critic）](../methods/sac.md) — 用同任务的离策略路线对照回放缓冲、熵项及采样效率。

## 参考来源

- [skrl 来源归档](../../sources/repos/skrl.md)
- [Humanoid Motion Intelligence 仓库归档](../../sources/repos/humanoid-motion-intelligence.md)
- [开源项目主表（上游）](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)

## 推荐继续阅读

- [官方入口](https://github.com/Toni-SM/skrl)
- [Humanoid Motion Intelligence 知识库实体页](./humanoid-motion-intelligence.md)

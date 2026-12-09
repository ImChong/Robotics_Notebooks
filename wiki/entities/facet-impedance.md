---
type: entity
tags: [loco-manipulation, humanoid, contact, hmi-opensource-table, project]
status: complete
updated: 2026-12-09
summary: "FACET：把虚拟质量－弹簧－阻尼系统的短时响应作为强化学习跟踪目标，让机器人在外力和接触下产生可控阻抗行为；主要量化和实机验证来自四足平台，人形移动操作属于方法迁移方向。"
related:
  - ../tasks/loco-manipulation.md
  - ../concepts/whole-body-control.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/hmi-opensource-projects-coverage.md
sources:
  - ../../sources/sites/facet-impedance.md
  - ../../sources/repos/humanoid-motion-intelligence.md
  - ../../sources/papers/facet-impedance_arxiv_2505_06883.md
  - ../../sources/repos/btx0424-active-adaptation.md
arxiv: "2505.06883"
original:
  - ../../sources/papers/facet-impedance_arxiv_2505_06883.md
---

# FACET

[FACET](https://facet.pages.dev/) 收录于具身智能研究室 [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md) 的「LocoManip」分组，是本库为该入口建立的独立详情节点。

## 一句话定义

把虚拟质量－弹簧－阻尼系统的短时响应作为强化学习跟踪目标，让机器人在外力和接触下产生可控阻抗行为；主要量化和实机验证来自四足平台，人形移动操作属于方法迁移方向。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| FACET | Force-Adaptive Control via Impedance Reference Tracking | 用虚拟阻抗参考训练力自适应策略 |
| LocoManip | Loco-Manipulation | 移动与操作同一闭环 |
| RL | Reinforcement Learning | 接触丰富任务的策略学习 |
| WBC | Whole-Body Control | 全身多任务控制 |

## 为什么重要

移动操作时，底座保持和末端柔顺是两个可分别设定的目标。FACET 把期望外力响应变成位置与速度参考，再通过 RL 学到可随指令调节的柔顺性。

## 核心原理

### 在技术路线中的位置

| 字段 | 内容 |
|------|------|
| 主表分组 | LocoManip |
| 官方入口 | https://facet.pages.dev/ |
| 开源状态（据主表） | 以项目页/论文为准；入库时按主表定位归档 |

主表给出的技术定位可压缩为：

> 把虚拟质量－弹簧－阻尼系统的短时响应作为强化学习跟踪目标，让机器人在外力和接触下产生可控阻抗行为；主要量化和实机验证来自四足平台，人形移动操作属于方法迁移方向。

阅读时建议抓住三点：**(1) 输入是什么数据或观测；(2) 输出是参考轨迹、策略、数据还是中间件能力；(3) 公开材料能否支撑训练/部署复现。**

### 流程直觉（对照主表叙事）

```mermaid
flowchart LR
  A["上游数据 / 观测 / 配置"] --> B["FACET"]
  B --> C["下游策略 / 部署 / 评测"]
```

具体模块边界以官方文档为准；本页不替代 README。

## 原文核对

参考模型将虚拟弹簧阻尼积分成平滑位置、速度目标，学生仅依赖可部署观测。表 2 使用相同归一化口径，平滑学生位置误差 5.18，开环目标学生 10.31。图 6 的 10 kg 是 Go2 经滑轮拉负载的设置。

[论文 PDF](https://arxiv.org/pdf/2505.06883v2) · [原文归档](../../sources/papers/facet-impedance_arxiv_2505_06883.md)

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant T as train_ppo.py
  participant E as 训练环境与任务配置
  participant I as Impedance command
  participant P as PPO policy
  T->>E: 由配置构造仿真和观测
  E->>I: 每个仿真子步更新外力并积分参考目标
  I->>E: 提供位置与速度跟踪参考
  T->>P: 收集 rollout 后调用 train_op
  P->>E: 根据观测给出下一步控制
```

图覆盖官方仓可定位的 FACET 训练组件。FACET 专属 README 的 Usage 仍未给完整命令，不能据通用 PPO 快速开始推断论文检查点可一键复刻。

> 核对依据（2026-12-09）：[`btx0424/active-adaptation@c0d6f5aa`](https://github.com/btx0424/active-adaptation/tree/c0d6f5aa6146814803090b5f6f19aafb8ce6f792) · [`README.md`](https://github.com/btx0424/active-adaptation/blob/c0d6f5aa6146814803090b5f6f19aafb8ce6f792/README.md)、[`scripts/train_ppo.py`](https://github.com/btx0424/active-adaptation/blob/c0d6f5aa6146814803090b5f6f19aafb8ce6f792/scripts/train_ppo.py)、[`projects/facet/task/facet/Go2Force.yaml`](https://github.com/btx0424/active-adaptation/blob/c0d6f5aa6146814803090b5f6f19aafb8ce6f792/projects/facet/task/facet/Go2Force.yaml)、[`projects/facet/facet_commands/impedance.py`](https://github.com/btx0424/active-adaptation/blob/c0d6f5aa6146814803090b5f6f19aafb8ce6f792/projects/facet/facet_commands/impedance.py)。

## 工程实践

分开验收拉动负载、碰撞响应和参考跟踪。多刚体参考的运动可达性与实机受力估计仍需额外检查。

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

- [移动操作纵深路线](../../roadmap/depth-loco-manipulation.md) · 对应 Stage 3。
- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md) — 虚拟质量–弹簧–阻尼响应作为跟踪目标塑造策略，四足实证与人形迁移设想应分开表述。

- [loco-manipulation](../tasks/loco-manipulation.md)
- [whole-body-control](../concepts/whole-body-control.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [开源主表覆盖索引](../queries/hmi-opensource-projects-coverage.md)

## 参考来源

- [原文归档](../../sources/papers/facet-impedance_arxiv_2505_06883.md)
- [官方源码及版本](../../sources/repos/btx0424-active-adaptation.md)
- [FACET 来源归档](../../sources/sites/facet-impedance.md)
- [Humanoid Motion Intelligence 仓库归档](../../sources/repos/humanoid-motion-intelligence.md)
- [开源项目主表（上游）](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)

## 推荐继续阅读

- [官方入口](https://facet.pages.dev/)
- [Humanoid Motion Intelligence 知识库实体页](./humanoid-motion-intelligence.md)

---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, resource]
status: complete
updated: 2026-12-10
code: https://github.com/berkeleylearnverify/verifai
summary: "Falsification and formal-analysis toolkit for autonomy and cyber-physical systems."
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/vla.md
sources:
  - ../../sources/repos/pai_awesome_resource_325_verifai.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_resource_325_verifai.md
---

# VerifAI

**VerifAI** 收录于 awesome-physical-ai（natnew）**第 325/384** 条，分组 **Safety & Robustness**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Falsification and formal-analysis toolkit for autonomy and cyber-physical systems.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| VLA | Vision-Language-Action | 资源条目常见落点 |
| Sim2Real | Simulation to Real | 部署与迁移对照 |

## 为什么重要

- Falsification and formal-analysis toolkit for autonomy and cyber-physical systems.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 325/384 |
| 分组 | Safety & Robustness |
| 来源清单 | natnew |
| 主链接 | <https://github.com/BerkeleyLearnVerify/VerifAI> |
| 代码/仓库 | <https://github.com/berkeleylearnverify/verifai> |

## 核心原理

Falsification and formal-analysis toolkit for autonomy and cyber-physical systems.

该条目在 Physical AI 清单中的角色是 **resource**，分组 **Safety & Robustness**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://github.com/BerkeleyLearnVerify/VerifAI> |
| 代码/仓库 | <https://github.com/berkeleylearnverify/verifai> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 机制与架构图

```mermaid
flowchart LR
    CAT["awesome-physical-ai (natnew #325/384)"] --> GRP["分组: Safety & Robustness (resource)"]
    GRP --> ENT["VerifAI (证伪与形式化分析工具包)"]
    ENT --> SCOPE["适用对象 (自主系统与信息物理系统)"]
    ENT --> REPO["官方仓库 (BerkeleyLearnVerify/VerifAI)"]
    ENT --> MAP["站内关联 (Physical AI 技术地图 / Sim2Real / VLA)"]
```

## 源码运行时序图

依据 `BerkeleyLearnVerify/VerifAI` `src/verifai/server.py`、`client.py`、`scenic_server.py` 与 `domain_sampler.py`，展示语义特征采样器驱动外部仿真器（CARLA/X-Plane/Webots）并检验时序逻辑规格（Falsification）的闭环。

```mermaid
sequenceDiagram
  autonumber
  participant Server as "verifai/server.py / scenic_server.py"
  participant Samp as "FeatureSampler / DomainSampler"
  participant Sim as "外部仿真器 Client (client.py)"
  participant Spec as "STL/MTL 形式化监视器"
  Server->>Samp: 根据 sampler_type (random/grid/halton/主动采样) 采样抽象场景参数
  Samp-->>Sim: 通过 socket/dill 下发样本配置到仿真端
  Sim-->>Server: 仿真运行并返回观测轨迹与 ML 感知系统输出
  Server->>Spec: 评估时序逻辑规约稳健值 rho
  Spec-->>Samp: 反馈反例/稳健度以引导下一轮参数 falsification
```

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)
- [Robot Simulation Integration · 机器人仿真环境集成](../methods/robot-simulation-integration.md)：VerifAI 可在闭环仿真环境中执行场景伪证与形式化分析，协助定位自主系统在仿真边界条件下的失效模式。
- [Safe RL（安全强化学习）](../methods/safe-rl.md)：VerifAI 聚焦自主系统与信息物理系统的安全验证与鲁棒性分析，可与安全强化学习的约束满足和边界防护形成互补。

## 参考来源

- [`sources/repos/pai_awesome_resource_325_verifai.md`](../../sources/repos/pai_awesome_resource_325_verifai.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://github.com/BerkeleyLearnVerify/VerifAI>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://github.com/BerkeleyLearnVerify/VerifAI)

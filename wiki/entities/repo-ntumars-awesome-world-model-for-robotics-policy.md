---
type: entity
status: complete
project_id: repo-ntumars-awesome-world-model-for-robotics-policy
updated: '2026-12-10'
tags:
- repo
- github
summary: NTUMARS/Awesome-World-Model-for-Robotics-Policy 的仓库级技术档案；综述 arXiv:2605.00080 配套的机器人策略世界模型论文、模型与基准策划索引。
code: https://github.com/NTUMARS/Awesome-World-Model-for-Robotics-Policy
repository_owner: NTUMARS
original:
- ../../sources/repos/repo-ntumars-awesome-world-model-for-robotics-policy.md
sources:
- ../../sources/repos/repo-ntumars-awesome-world-model-for-robotics-policy.md
related:
- ../methods/ai-benchmark-evaluation.md
- ../methods/engineering-simulation-workflow.md
---

# Awesome-World-Model-for-Robotics-Policy 仓库详情 | NTUMARS/Awesome-World-Model-for-Robotics-Policy

## 一句话定义

`NTUMARS/Awesome-World-Model-for-Robotics-Policy` 是综述论文《World Model for Robot Learning: A Comprehensive Survey》（arXiv:2605.00080）的官方伴随文献清单，集中索引面向机器人策略学习的世界模型论文、代码、评测基准与数据集。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| IDM | Inverse Dynamics Model | 逆动力学模型，根据世界模型预测的未来图像/隐状态反推机器人执行动作 |
| VLA | Vision-Language-Action | 视觉-语言-动作模型，清单中单独设节追踪与世界模型融合的统一 VLA 架构 |
| MoE | Mixture-of-Experts | 混合专家架构，用于区分将视觉预测与动作生成解耦的 MoE/MoT 式策略设计 |
| RL | Reinforcement Learning | 强化学习，清单在「World Model as Simulator」下归类用于策略后训练与仿真器的世界模型 |

## 为什么重要

近年来机器人策略学习与视频/隐空间世界模型快速合流，出现了直接把世界模型当作策略（IDM、MoT、统一 VLA）、当作物理/视觉仿真器（支持 RL 后训练与闭环评估）以及合成轨迹数据生成器等不同技术路线。该仓库按技术范式系统梳理了截至 2026 年的代表性论文及关联代码/模型链接，可作为机器人世界模型方向的文献检索起点，同时应注意将清单中的外部项目视为独立实体而非由此仓库发布。

## 核心机制与资料入口

全仓仅含 `README.md` 一个文件，结构围绕“世界模型在机器人策略学习中的角色”组织：
1. **World Model as Policy**：细分为早期子目标图像/视频 IDM 策略与 3D 感知 IDM 扩展、单骨干（Single-backbone）策略、MoE/MoT 式专家耦合策略、统一 VLA（Unified VLA）模型以及隐空间世界建模（Latent-space World Modeling）。
2. **World Model as Simulator 及外围资源**：整理将世界模型用作交互仿真环境、强化学习策略优化器、视频生成骨干、机器人世界模型评测基准（benchmarks）与数据集（datasets）的文献入口，并持续通过 GitHub Issue / PR 接收元数据纠错与增补。

### 项目流程

```mermaid
flowchart LR
    Survey["综述论文 (arXiv:2605.00080)"] --> Taxonomy["按策略/仿真器/基准角色建立分类目录"]
    Taxonomy --> Index["README.md 维护论文 + 代码 + HF 模型 + 主页链接"]
    Community["社区 Issue / PR 纠错与增补"] --> Index
    Index --> Portal["配套网页 (ntumars.github.io/wm-robot-survey/)"]
```

## 源码运行时序图

**不适用**：本仓库全仓仅包含单篇文献导航文件 `README.md`，不托管任何可运行代码、模型权重或测试脚本；清单所列具体开源实现须前往对应第三方仓库查看。

## 工程实践

- **实体隔离阅读**：检索到目标方法后，应跳转其对应的论文原文（arXiv）与独立源码仓库核查真实工程依赖、观测输入与开源协议，不把综述清单的归纳当成具体项目的能力保证。
- **时效性核对**：面向 2025–2026 年高频更新的 VLA/世界模型预印本，阅读时建议同步对照 arXiv 论文修订日期与代码仓是否真正释放可运行训练/评测脚本。

## 局限

- 本页是对固定提交 `5f69b4e62e4190df9fa0b48a632e02537a79924d` 唯一文件 `README.md` 的静态阅读核对，未对清单中链接的各篇论文或外部源码仓库做逐一核查。
- 仓库未设置 `LICENSE` 文件，且不提供代码实现或基准复现脚本；部分收录论文（如近期 arXiv 预印本）尚未开源代码或权重。

## 关联页面

- [ai-benchmark-evaluation](../methods/ai-benchmark-evaluation.md)
- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/NTUMARS/Awesome-World-Model-for-Robotics-Policy)
- [核对的 README](https://github.com/NTUMARS/Awesome-World-Model-for-Robotics-Policy/blob/5f69b4e62e4190df9fa0b48a632e02537a79924d/README.md)
- [档案与版本信息](../../sources/repos/repo-ntumars-awesome-world-model-for-robotics-policy.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)

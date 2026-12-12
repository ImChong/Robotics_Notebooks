---
type: overview
tags: [overview, survey, vla, deployment, world-model, humanoid, technology-map]
status: complete
updated: 2026-12-12
related:
  - ../entities/fluxvla-engine.md
  - ../entities/paper-jeplo.md
  - ../entities/paper-dido-wam.md
  - ../entities/paper-ressafe.md
  - ../methods/vla.md
  - ../concepts/world-action-models.md
sources:
  - ../../sources/blogs/wechat_embodied_station_12_papers_vla_deploy_2026-09-16.md
original: ../../sources/blogs/wechat_embodied_station_12_papers_vla_deploy_2026-09-16.md
summary: "具身智能小站 2026-09-16 十二篇盘点：VLA 工程闭环、退化感知足式、一步 WAM、系统韧性与语义通信五条阅读线。"
---

# VLA 部署与系统可靠性：12 篇论文阅读坐标

> **本页定位**：为 [具身智能小站 · 12 篇盘点](https://mp.weixin.qq.com/s/nsAslK7HCyhUaViGkSVgWA)（2026-09-16）提供按问题组织的阅读坐标。

## 一句话定义（要点）

**「代码能否帮部署」取决于工程契约是否统一、感知退化是否被评测、以及安全/通信是否进入闭环——而非再多一个策略结构。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| WAM | World Action Model | 世界–动作联合模型 |
| WBC | Whole-Body Control | 人形全身控制 |
| GoC | Goal-Oriented Communications | 目标导向通信 |

## 为什么重要（单独做这张地图）

- 一次列出 12 篇方向跨度大的工作；需要按「工程契约—世界模型—感知足式—安全通信」组织的横切面索引。
- **12 篇各有一页**，可逐篇点开核对部署链路与开源可用性。

## 流程总览

```mermaid
flowchart TB
  subgraph ENG["工程与部署"]
    FV[FluxVLA Engine]
    RR[RobResilience]
    GC[Goal-Oriented Comms]
  end
  subgraph WM["世界模型与策略"]
    DIDO[DIDO 一步 WAM]
    WB[WholeBodyWAM]
    WLA[WLA³ 潜动作]
    SD[SlotDiT]
  end
  subgraph PER["感知与操作"]
    JP[JEPLO LiDAR]
    PX[ProxiDex]
    SP[StereoPatch]
  end
  subgraph SAFE["安全"]
    RS[ResSafe]
  end
  ENG --> GOAL[可部署具身系统]
  WM --> GOAL
  PER --> GOAL
  SAFE --> GOAL
```

## 分组索引

### VLA 工程与系统

| 论文 | 节点 | 开源 |
|------|------|------|
| FluxVLA Engine | [fluxvla-engine](../entities/fluxvla-engine.md) | 已开源 |
| RobResilience | [paper-robresilience](../entities/paper-robresilience.md) | 已开源 |
| Goal-Oriented Comms | [paper-goal-oriented-comms-physical-ai](../entities/paper-goal-oriented-comms-physical-ai.md) | 待发布 |

### 世界模型与动作

| 论文 | 节点 | 开源 |
|------|------|------|
| DIDO | [paper-dido-wam](../entities/paper-dido-wam.md) | 已开源 |
| WholeBodyWAM | [paper-wholebodywam](../entities/paper-wholebodywam.md) | 待发布 |
| WLA³ | [paper-wla3](../entities/paper-wla3.md) | 待发布 |
| SlotDiT | [paper-slotdit](../entities/paper-slotdit.md) | 待发布 |

### 感知与足式

| 论文 | 节点 | 开源 |
|------|------|------|
| JEPLO | [paper-jeplo](../entities/paper-jeplo.md) | 已开源 |
| ProxiDex | [paper-proxidex](../entities/paper-proxidex.md) | 待发布 |
| StereoPatch | [paper-stereopatch](../entities/paper-stereopatch.md) | 部分开源 |

### 安全与其它

| 论文 | 节点 | 开源 |
|------|------|------|
| ResSafe | [paper-ressafe](../entities/paper-ressafe.md) | 待发布 |
| Machine Zygote | [paper-machine-zygote](../entities/paper-machine-zygote.md) | 已开源 |

## 工程实践

- **优先复用统一工程契约与退化基线：** 关注从数据、仿真到真机闭环时，优先从 [FluxVLA Engine](../entities/fluxvla-engine.md) 与 [JEPLO](../entities/paper-jeplo.md) 切入，检查接口契约和感知退化鲁棒性，而非孤立对比单点准确率。
- **开源状态分层落地：** 12 篇中 5 篇核心代码已开源、1 篇部分开源、6 篇尚待发布；落地选型优先采用已开源仓库，待发布项目先参考其架构设计并跟踪后续代码发布。

## 局限与边界

- **索引定位与汇总性质：** 本地图基于 2026-09-16 公众号盘点按专题重新编排，各论文具体性能指标（如 DIDO 在 LIBERO/RoboTwin 成功率等）的复现与严谨实验条件需以各自实体页与原始论文为准。

## 关联页面

- [VLA](../methods/vla.md)
- [World Action Models](../concepts/world-action-models.md)
- [Safety Filter](../concepts/safety-filter.md)
- [VLA 部署指南](../queries/vla-deployment-guide.md)

## 参考来源

- [wechat_embodied_station_12_papers_vla_deploy_2026-09-16.md](../../sources/blogs/wechat_embodied_station_12_papers_vla_deploy_2026-09-16.md)

## 推荐继续阅读

- [FluxVLA Engine](../entities/fluxvla-engine.md)
- [ResSafe](../entities/paper-ressafe.md)

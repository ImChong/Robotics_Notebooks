---
type: overview
tags: [overview, survey, control, navigation, vla, manipulation, humanoid, technology-map]
status: complete
updated: 2026-12-09
related:
  - ../entities/paper-elastiqp.md
  - ../entities/paper-wave-go.md
  - ../entities/paper-gpt-policy.md
  - ../entities/paper-wholebodywam-unimotion-4k.md
  - ../methods/vla.md
  - ../concepts/whole-body-control.md
original:
  - ../../sources/papers/elastiqp_arxiv_2609_19080.md
  - ../../sources/papers/wave-go_arxiv_2609_18193.md
  - ../../sources/papers/gpt-policy_arxiv_2609_19138.md
  - ../../sources/papers/dreaming-sound-of-contact_arxiv_2609_19137.md
  - ../../sources/papers/fetch-my-beer_arxiv_2609_18119.md
  - ../../sources/papers/opendexgrasp_arxiv_2609_18117.md
  - ../../sources/papers/wholebodywam_unimotion_arxiv_2609_18197.md
  - ../../sources/papers/pointzero_arxiv_2609_19142.md
  - ../../sources/papers/fierce_arxiv_2609_18651.md
  - ../../sources/papers/robovad_arxiv_2609_17843.md
  - ../../sources/papers/decentralized-multi-humanoid-pickup_arxiv_2609_17824.md
sources:
  - ../../sources/blogs/wechat_embodied_station_11_papers_constraint_control_2026-09-20.md
summary: "具身智能小站 2026-09-20 十一篇盘点：约束 QP 可部署、可中断 WM 导航、VLM in-context、力/液体/灵巧操作与人形协作五条阅读线。"
---

# 约束冲突与可继续执行：11 篇论文阅读坐标

> **本页定位**：为 [具身智能小站 · 11 篇盘点](https://mp.weixin.qq.com/s/RozDRLth62xgulo4ccIBMw)（2026-09-20）提供按问题组织的阅读坐标。

## 一句话定义

**「动作还能继续」取决于三层：QP/控制器在不可行时如何软化、世界模型/智能体在执行中如何反悔与验证、操作层如何把力与动态稳定写进闭环——而非单点换更大模型。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| QP | Quadratic Programming | 约束二次规划 |
| WM | World Model | 世界/动作预测模型 |
| VLM | Vision-Language Model | 视觉–语言模型智能体 |
| WAM | World Action Model | 世界–动作联合模型 |

## 为什么重要

- 「求解器有解」「能暂停重规划」「能完成任务」是三种不同的证据，不应互相代替。
- 11 篇保留独立详情节点；按关心的失效类型选读，不以技术地图替代逐篇论文评测。

## 流程总览

```mermaid
flowchart TB
  subgraph CTRL["控制与导航"]
    EQ[ElastiQP 始终可行 QP]
    WG[WAVE-Go 可中断 WM 导航]
  end
  subgraph AGENT["智能体与学习"]
    GP[GPT-Policy VLM in-context]
    PZ[PointZero 3D 动力学先验]
    FI[FIERCE 专才 RL]
  end
  subgraph MANIP["接触与操作"]
    DS[Dreaming Sound 音频力]
    FB[Fetch My Beer 液体稳定]
    OD[OpenDexGrasp 任务抓取]
  end
  subgraph HUM["人形与协作"]
    WB[WholeBodyWAM 全身 WAM]
    MH[decMHT 多人形搬运]
  end
  subgraph EVAL["评测"]
    RV[RoboVAD 异常检测基准]
  end
  CTRL --> GOAL[可继续执行的具身系统]
  AGENT --> GOAL
  MANIP --> GOAL
  HUM --> GOAL
  EVAL --> GOAL
```

## 分组索引

### 控制与导航（深读 + 跟进）

| 论文 | 节点 | 开源 |
|------|------|------|
| ElastiQP | [paper-elastiqp](../entities/paper-elastiqp.md) | 已开源 |
| WAVE-Go | [paper-wave-go](../entities/paper-wave-go.md) | 源码覆盖包；另需外部依赖，不等于论文同设复跑 |
| GPT-Policy | [paper-gpt-policy](../entities/paper-gpt-policy.md) | 已开源 |

### 力感知、液体与灵巧操作

| 论文 | 节点 | 开源 |
|------|------|------|
| Dreaming the Sound of Contact | [paper-dreaming-sound-of-contact](../entities/paper-dreaming-sound-of-contact.md) | 待发布 |
| Fetch My Beer | [paper-fetch-my-beer](../entities/paper-fetch-my-beer.md) | 待发布 |
| OpenDexGrasp | [paper-opendexgrasp](../entities/paper-opendexgrasp.md) | 待发布 |

### 世界模型、专才与基准

| 论文 | 节点 | 开源 |
|------|------|------|
| WholeBodyWAM | [paper-wholebodywam-unimotion-4k](../entities/paper-wholebodywam-unimotion-4k.md) | 待发布 |
| PointZero | [paper-pointzero](../entities/paper-pointzero.md) | 已发代码、合成数据及权重；许可和复现实验范围分开 |
| FIERCE | [paper-fierce](../entities/paper-fierce.md) | 仓库只有 README，未核实可运行发布 |
| RoboVAD | [paper-robovad](../entities/paper-robovad.md) | 论文列 Zenodo 记录；未核实可下载文件及运行代码 |

### 多人形协作

| 论文 | 节点 | 开源 |
|------|------|------|
| decMHT | [paper-decentralized-multi-humanoid-pickup](../entities/paper-decentralized-multi-humanoid-pickup.md) | 待发布 |

## 工程实践

| 想解决的问题 | 优先读 | 自己的验证记录 |
|---|---|---|
| 约束冲突后仍要输出控制指令 | ElastiQP | 注入不可行情形，分别记录哪些约束违背、违背量、求解时延和恢复时长；不要只看有无解。 |
| 长动作执行途中发现新障碍 | WAVE-Go、RoboVAD | 分开统计发现异常、触发中断和恢复任务；异常检测指标不能替代导航闭环成功。 |
| 新任务没有本体标注或执行先验 | GPT-Policy、PointZero、FIERCE | 对照示范来源、是否更新参数、是否有真机交互，并记录测试对象或场景是否留出。 |
| 接触、液体或多人搬运出现失稳 | Dreaming the Sound of Contact、Fetch My Beer、OpenDexGrasp、WholeBodyWAM、decMHT | 除任务成功外，分别记录接触误差、液体溢出、抓取后是否能操作、姿态或负载误差，不用一个平均数遮盖失效模式。 |

## 局限

这些研究的问题与设备不同，不能把求解器可行性、仿真成功率、异常检测性能和真机个案排成同一个榜单。论文有项目页、代码或数据中的一项，也不等于复现所需资产齐全。以下索引应结合各详情的原文版本、评测分母和发布缺项阅读。

## 关联页面

- [Whole-Body Control](../concepts/whole-body-control.md)
- [World Action Models](../concepts/world-action-models.md)
- [VLA](../methods/vla.md)
- [Loco-Manipulation](../tasks/loco-manipulation.md)

## 参考来源

- 技术与评测依据：分组索引所列 11 项的独立论文归档。
- 策展线索：[wechat_embodied_station_11_papers_constraint_control_2026-09-20.md](../../sources/blogs/wechat_embodied_station_11_papers_constraint_control_2026-09-20.md)

## 推荐继续阅读

- [ElastiQP](../entities/paper-elastiqp.md)
- [GPT-Policy](../entities/paper-gpt-policy.md)

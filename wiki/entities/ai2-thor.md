---
type: entity
tags:
- entity
- simulator
- embodied-ai
- interactive-3d
- visual-ai
- ai2
- paper
- awesome-sim2real
- longchao-sim2real
status: complete
updated: 2026-12-07
related:
- ./habitat-sim.md
- ./igibson.md
- ./matterport3d-simulator.md
- ../tasks/vision-language-navigation.md
- ../overview/sim-platforms-decade-technology-map.md
- ../entities/awesome-sim2real.md
- ../overview/lc-awesome-sim2real-technology-map.md
- ../concepts/sim2real.md
- ../methods/reinforcement-learning.md
- ../tasks/locomotion.md
- ../tasks/manipulation.md
sources:
- ../../sources/repos/ai2thor-official.md
- ../../sources/blogs/wechat_shenlan_sim_platforms_top8_decade.md
- ../../sources/papers/lc_awesome_sim2real_1712_05474_ai2-thor-an-interactive-3d-environment-f.md
- ../../sources/papers/lc_awesome_sim2real_catalog.md
- ../../sources/repos/awesome-sim2real.md
summary: 艾伦人工智能研究所 2017 年推出的交互式 3D 室内环境：高质量视觉渲染 + 细粒度物体状态交互，推动从被动视觉识别到主动具身交互的范式转变。
project_id: ai2-thor
arxiv: '1712.05474'
original:
  - ../../sources/papers/lc_awesome_sim2real_1712_05474_ai2-thor-an-interactive-3d-environment-f.md
---

# AI2-THOR

**AI2-THOR**（An Interactive 3D Environment for Visual AI）是艾伦人工智能研究所（AI2）于 2017 年推出的早期代表性 **交互式 3D 室内仿真环境**，面向视觉 AI 与具身交互研究。

## 一句话定义

> AI2-THOR 把「能看」推进到「能改环境状态」：不仅渲染高质量室内场景，还允许智能体打开微波炉、切苹果、改变物体温度等 **细粒度状态交互**，为指令跟随与视觉问答提供关键测试床。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| AI2 | Allen Institute for AI | 美国艾伦人工智能研究所 |
| VQA | Visual Question Answering | 视觉问答任务 |
| IL | Imitation Learning | 从演示学习策略 |
| RGB | Red Green Blue | 三通道彩色图像观测 |

| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| MDP | Markov Decision Process | 状态–动作–转移–奖励形式化 |
| DR | Domain Randomization | 域随机化 |
| FM | Foundation Model | 大模型/基础模型增强迁移 |

## 为什么重要

在 CV 与 NLP 交汇的早期，社区需要 **可重复、可交互** 的 3D 环境来评估「理解指令并在环境中行动」的智能体。AI2-THOR 的贡献在于：

1. **状态可变交互**：物体不仅有几何，还有开关、温度、切片等 **语义状态**——超越静态场景分类。
2. **室内视觉基准**：为 embodied AI 提供标准化房间布局与物体库，降低环境搭建摩擦。
3. **范式转折锚点**：与 [Matterport3D Simulator](./matterport3d-simulator.md)（真实扫描导航）、[Habitat](./habitat-sim.md)（高速渲染）形成 **视觉交互 → 真实感导航 → 吞吐** 的不同演进支路。

## 核心原理

- **场景与物体库**：多房间室内布局 + 可交互日常物体。
- **状态机式交互**：操作触发物体状态转移（开/关、加热、切割等）。
- **Agent 接口**：支持第一/第三人称 RGB 观测与离散/连续动作（随版本演进）。

## 机制与架构图

```mermaid
flowchart LR
  Scene["场景与物体库（多房间室内布局与日常物体）"] -->|"渲染第一/第三人称 RGB 观测"| Agent["具身智能体（VQA / IL / 视觉交互策略）"]
  Agent -->|"Agent 接口（离散或连续动作）"| State["状态机式交互（开关、加热、切割等语义状态转移）"]
  State -->|"更新几何与语义状态"| Scene
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as 任务代码
  participant B as Controller
  participant C as Server 传输
  participant D as Unity 场景
  A->>B: step 提交动作及参数
  B->>C: send 发送带动作的数据
  C->>D: 交付动作
  D->>C: 产生场景事件与元数据
  B->>C: receive 读取响应
  B->>A: 返回最新 Event
```

以 Python Controller 向 Unity 场景提交一个动作的公开接口为例。

> 核对依据（2026-12-07）：[`allenai/ai2thor@24f79883`](https://github.com/allenai/ai2thor/tree/24f79883b4889e3f0e6f4ae301808b9025872dfc) 的 [`README.md`](https://github.com/allenai/ai2thor/blob/24f79883b4889e3f0e6f4ae301808b9025872dfc/README.md)、[`ai2thor/controller.py`](https://github.com/allenai/ai2thor/blob/24f79883b4889e3f0e6f4ae301808b9025872dfc/ai2thor/controller.py)、[`ai2thor/server.py`](https://github.com/allenai/ai2thor/blob/24f79883b4889e3f0e6f4ae301808b9025872dfc/ai2thor/server.py)。

## 常见误区或局限

- **误区：AI2-THOR = VLN 平台** — 它更偏 **室内操作与视觉交互**；大规模语言导航基准见 [Matterport3D](./matterport3d-simulator.md) / [Habitat](./habitat-sim.md) 线。
- **局限：物理保真** — 早期版本物理简化；高保真操作与接触见 [SAPIEN](./sapien.md)、[ManiSkill2](./maniskill2.md) 等后继栈。

## 工程实践

为可复现实验固定 Unity 构建和场景 ID。记录动作、成功标志与返回 Event 的观测字段。

## 关联页面

- [十年仿真平台技术地图](../overview/sim-platforms-decade-technology-map.md)
- [Habitat-Sim](./habitat-sim.md) — 高速具身渲染对照
- [iGibson](./igibson.md) — 真实感场景 + 物理交互融合
- [视觉–语言导航](../tasks/vision-language-navigation.md)

- 列表实体：[AwesomeSim2Real](../entities/awesome-sim2real.md)
- 技术地图：[AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md)
- 方法/任务：[sim2real.md](../concepts/sim2real.md)、[locomotion.md](../tasks/locomotion.md)

- [reinforcement-learning](../methods/reinforcement-learning.md)
- [manipulation](../tasks/manipulation.md)

## 参考来源

- [AI2-THOR 官方实现](../../sources/repos/ai2thor-official.md)

- [sources/blogs/wechat_shenlan_sim_platforms_top8_decade.md](../../sources/blogs/wechat_shenlan_sim_platforms_top8_decade.md)
- Kolve et al., *AI2-THOR: An Interactive 3D Environment for Visual AI* — [arXiv](https://arxiv.org/abs/1712.05474)

- [`sources/papers/lc_awesome_sim2real_1712_05474_ai2-thor-an-interactive-3d-environment-f.md`](../../sources/papers/lc_awesome_sim2real_1712_05474_ai2-thor-an-interactive-3d-environment-f.md) — 本条目策展摘录
- [`sources/papers/lc_awesome_sim2real_catalog.md`](../../sources/papers/lc_awesome_sim2real_catalog.md) — 列表总表
- [`sources/repos/awesome-sim2real.md`](../../sources/repos/awesome-sim2real.md)
- 论文：<https://arxiv.org/abs/1712.05474>

## 推荐继续阅读

- [AI2-THOR 项目页](https://ai2thor.allenai.org/)
- [Matterport3D Simulator](./matterport3d-simulator.md) — VLN 真实感基准姊妹线

- [AwesomeSim2Real 仓库](https://github.com/LongchaoDa/AwesomeSim2Real)
- [原文](https://arxiv.org/abs/1712.05474)

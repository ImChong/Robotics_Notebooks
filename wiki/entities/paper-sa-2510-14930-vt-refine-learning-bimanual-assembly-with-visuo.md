---
type: entity
tags: [paper, curated-index, awesome-touch, sun254667-touch]
status: complete
updated: 2027-01-02
arxiv: "2510.14930"
venue: "CoRL 2025"
summary: "Combines real-world demonstrations, high-fidelity tactile simulation, and RL for precise bimanual assembly; diffusion policy trained on small demonstrations then refined via large-scale RL in simulated digital twin."
related:
  - ../entities/awesome-touch.md
  - ../overview/sun-awesome-touch-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/bimanual-manipulation.md
sources:
  - ../../sources/papers/sun_awesome_touch_2510_14930_vt-refine-learning-bimanual-assembly-wit.md
  - ../../sources/papers/sun_awesome_touch_catalog.md
  - ../../sources/repos/awesome-touch.md
  - ../../sources/repos/nvlabs-vt-refine-dppo.md
original:
  - ../../sources/papers/sun_awesome_touch_2510_14930_vt-refine-learning-bimanual-assembly-wit.md
authors:
  - "Binghao Huang"
  - "Jie Xu"
  - "Iretiayo Akinola"
  - "Wei Yang"
  - "Balakumar Sundaralingam"
  - "Rowland O'Flaherty"
  - "Dieter Fox"
  - "Xiaolong Wang"
  - "Arsalan Mousavian"
  - "Yu-Wei Chao"
  - "Yunzhu Li"
institutions: [columbia, nvidia, ucsd]
---

# VT-Refine

**VT-Refine: Learning Bimanual Assembly with Visuo-Tactile Feedback via Simulation Fine-Tuning** 收录于 [Awesome Touch](https://github.com/sun254667/awesome-touch) **第 035/065** 篇，分组 **53 Diffusion Policies for Tactile Manipulation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2510.14930v2 作者元数据](https://arxiv.org/abs/2510.14930v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2510.14930v2) 中明确匹配的已注册机构：Columbia University、NVIDIA、University of California, San Diego。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Combines real-world demonstrations, high-fidelity tactile simulation, and RL for precise bimanual assembly; diffusion policy trained on small demonstrations then refined via large-scale RL in simulated digital twin.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VTLA | Vision-Tactile-Language-Action | 视–触–语言–动作策略 |
| WM | World Model | 视触觉前向预测 |
| WAM | World Action Model | 世界–动作联合建模 |
| Sim2Real | Simulation to Real | 仿真到真机迁移 |

## 为什么重要

- Combines real-world demonstrations, high-fidelity tactile simulation, and RL for precise bimanual assembly; diffusion policy trained on small demonstrations then refined via large-scale RL in simulated digital twin.
- 想横向对照同一分组的其他工作，可以从 [Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Touch](../entities/awesome-touch.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph S1["阶段1：真实世界预训练"]
        D["真机遥操作示范（约 30 条 episode）：视觉 + 触觉 + 关节状态 + 动作"] --> BC["行为克隆：DDPM 扩散策略，预测 action chunk"]
    end
    BC -->|"预训练权重初始化 actor"| ACT
    subgraph S2["阶段2：仿真微调（数字孪生，TacSL 触觉仿真）"]
        PCV["仿真视觉点云 + 仿真触觉点云（经 FK 变换到相机系后合并）"] --> ENC["PointNet 编码器 + 本体感知 MLP"]
        ENC --> ACT["Actor：扩散策略 + 去噪噪声"]
        ACT --> AC["动作 chunk 在仿真中执行"]
        AC --> RW["稀疏奖励：装配成功为 1，否则 0"]
        CR["Critic（随机初始化）：输入低维环境状态，输出 value"] --> DPPO
        RW --> DPPO["DPPO：把去噪过程视为 MDP，用 PPO 更新"]
        DPPO --> ACT
    end
    ACT -->|"微调后策略"| RT["迁回真机评测（真实视觉触觉点云输入）"]
```

图依据：论文 §4 Visuo-Tactile Policy Optimization（Fig. 3 两阶段训练）与 §3 触觉仿真（Fig. 2）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 035/065 |
| 分组 | 53 Diffusion Policies for Tactile Manipulation |
| 出处 | CoRL 2025 |
| 论文 | <https://arxiv.org/abs/2510.14930> |

## 核心机制（归纳）

### 策展导读要点

Combines real-world demonstrations, high-fidelity tactile simulation, and RL for precise bimanual assembly; diffusion policy trained on small demonstrations then refined via large-scale RL in simulated digital twin.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2510.14930) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-touch-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-touch-technology-map.md) 的 **53 Diffusion Policies for Tactile Manipulation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「VT-Refine」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **53 Diffusion Policies for Tactile Manipulation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 训练调用者
  participant H as DPPO Hydra main
  participant C as Agent 配置
  participant A as Agent
  U->>H: 选择装配任务与阶段配置
  H->>C: 加载并定位所需的 agent 类
  H->>A: 构造 agent
  H->>A: 调用 run 进入训练或评测
```

图覆盖 VT-Refine 根仓锁定的 NVlabs/dppo 子模块。容器、数据和环境资产在各自入口准备。

> 核对依据（2026-12-07）：[`NVlabs/dppo@d8ee77fe`](https://github.com/NVlabs/dppo/tree/d8ee77fe465ee28734815384463e52bb385a62fa) 的 [`script/run.py`](https://github.com/NVlabs/dppo/blob/d8ee77fe465ee28734815384463e52bb385a62fa/script/run.py)。

## 常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 原文中的评测结果

论文 v2 用每指 12 × 32 个触觉单元和 SDF 接触近似生成法向读数，校准后将视觉点云与触觉点云投在同一坐标系。Table 1 中台式 ALOHA 的 00186 装配件，视触融合成功率从预训练的 55% 升至细化后的 90%。附录给出触觉标定、深度对齐和 DPPO 参数。

## 工程实践

对齐 FlexiTac 实测与仿真，依次记录离线预训练和在线装配微调配置。

## 局限

FlexiTac 的单元为 2 mm 且不直接测剪切。亚毫米与剪切敏感任务需要另行校准。

## 关联页面

- 列表实体：[Awesome Touch](../entities/awesome-touch.md)
- 技术地图：[Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [可核查的官方代码归档](../../sources/repos/nvlabs-vt-refine-dppo.md)

- [`sources/papers/sun_awesome_touch_2510_14930_vt-refine-learning-bimanual-assembly-wit.md`](../../sources/papers/sun_awesome_touch_2510_14930_vt-refine-learning-bimanual-assembly-wit.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_touch_catalog.md`](../../sources/papers/sun_awesome_touch_catalog.md) — 列表总表
- [`sources/repos/awesome-touch.md`](../../sources/repos/awesome-touch.md)
- 论文：<https://arxiv.org/abs/2510.14930>
- [arXiv PDF](https://arxiv.org/pdf/2510.14930)：已通读方法部分（实验与附录以略读为准）：§3 触觉传感器与触觉仿真、§4 Visuo-Tactile Policy Optimization（Stage 1/2、奖励）、§5.1–5.2 校准与实验设置

## 推荐继续阅读

- [Awesome Touch 仓库](https://github.com/sun254667/awesome-touch)
- [原文](https://arxiv.org/abs/2510.14930)

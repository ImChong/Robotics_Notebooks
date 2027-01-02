---
type: entity
tags: [paper, curated-index, awesome-sim2real, longchao-sim2real]
status: complete
updated: 2027-01-02
arxiv: "2412.05789"
summary: "LongchaoDa AwesomeSim2Real 收录；分组 Observation / Foundation Models。 本页是清单索引，细节以原文为准。"
related:
  - ../entities/awesome-sim2real.md
  - ../overview/lc-awesome-sim2real-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/lc_awesome_sim2real_2412_05789_infiniteworld-a-unified-scalable-simulat.md
  - ../../sources/papers/lc_awesome_sim2real_catalog.md
  - ../../sources/repos/awesome-sim2real.md
original: ../../sources/papers/lc_awesome_sim2real_2412_05789_infiniteworld-a-unified-scalable-simulat.md
authors:
  - "Pengzhen Ren"
  - "Min Li"
  - "Zhen Luo"
  - "Xinshuai Song"
  - "Ziwei Chen"
  - "Weijia Liufu"
  - "Yixuan Yang"
  - "Hao Zheng"
  - "Rongtao Xu"
  - "Zitong Huang"
  - "Tongsheng Ding"
  - "Luyang Xie"
  - "Kaidong Zhang"
  - "Changfei Fu"
  - "Yang Liu"
  - "Liang Lin"
  - "Feng Zheng"
  - "Xiaodan Liang"
institutions: [sustech, sysu, peng-cheng-lab]
---

# InfiniteWorld

**InfiniteWorld: A Unified Scalable Simulation Framework for General Visual-Language Robot Interaction** 收录于 [AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real) **第 054/139** 篇，分组 **Observation / Foundation Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2412.05789v1 作者元数据](https://arxiv.org/abs/2412.05789v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2412.05789v1) 中明确匹配的已注册机构：Southern University of Science and Technology、Sun Yat-sen University、Peng Cheng Laboratory。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

LongchaoDa AwesomeSim2Real 收录；分组 Observation / Foundation Models。 本页是清单索引，细节以原文为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| MDP | Markov Decision Process | 状态–动作–转移–奖励形式化 |
| DR | Domain Randomization | 域随机化 |
| FM | Foundation Model | 大模型/基础模型增强迁移 |

## 为什么重要

- LongchaoDa AwesomeSim2Real 收录；分组 Observation / Foundation Models。 本页是清单索引，细节以原文为准。
- 想横向对照同一分组的其他工作，可以从 [AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md) 逐条展开。
- 顺着列表实体 [AwesomeSim2Real](../entities/awesome-sim2real.md) 与站内 Sim2Real 方法/任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph SRC["资产来源 (NVIDIA Isaac Sim 平台)"]
        L["语言驱动场景生成与编辑 (基于 HOLODECK, 含 236 种地板/墙面纹理替换)"]
        O["单图像转 3D 物体重建 + 可控关节物体生成"]
        R["Real2Sim: 拍摄图像 -> 改进 PGSR (Depth Pro 深度 + 局部平面法向正则) -> 网格 -> 后处理"]
        U["开源场景 / 物体资产 (HSSD, HM3D, 3D Front, PartNet-mobility 等) 转换脚本"]
    end
    R --> A["Annot8-3D: Point Transformer V3 粗分割 -> SAM2Point 正负提示交互式精修 -> 人工微调"]
    L --> LIB["统一 .usd 3D 资产库"]
    O --> LIB
    A --> LIB
    U --> LIB
    LIB --> SIM["InfiniteWorld 仿真器 (Stretch 机器人)"]
    SIM --> B["基准任务: 物体 Loco-Navigation / Loco-Manipulation / 场景图协同探索 (SGCE) / 开放世界社交移动操作 (OWSMM)"]
    GPT["GPT-4o 结合 HSSD 场景语义生成任务指令"] --> B
```

图依据：论文 §3.1-§3.4、§4.1-§4.2 / Fig.1-3（Annot8-3D 的输出汇入资产库、资产经仿真器进入基准为按文中描述的归纳连线）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 054/139 |
| 分组 | Observation / Foundation Models |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2412.05789> |

## 核心机制（归纳）

### 策展导读要点

LongchaoDa AwesomeSim2Real 收录；分组 Observation / Foundation Models。 本页是清单索引，细节以原文为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2412.05789) 为准。
- 横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 的 **Observation / Foundation Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome 列表可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「InfiniteWorld」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Observation / Foundation Models**；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区与局限

1. 不要把 Awesome 条目的分组标签当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant R as real2sim/ + generation scene/
    participant B as benchmark/Benchmark1.py|Benchmark2.py
    participant K as demo_keyboard_control.py / demo_keyboard_control_h1.py
    participant I as Isaac Sim + HSSD USD 场景
    R->>I: 经实景重建或程序化生成构筑包含全局占用图的可交互场景 USD
    B->>I: 加载任务 JSON 驱动多智能体与移动操作评估基准
    K-->>I: 支持 Stretch 与 Unitree H1 在开放场景中的交互控制及测试
```
上述时序依据 `pzhren/InfiniteWorld` 仓库 `real2sim/`、`generation scene/` 与 `benchmark/` 脚本说明。

## 关联页面

- 列表实体：[AwesomeSim2Real](../entities/awesome-sim2real.md)
- 技术地图：[AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md)
- 方法/任务：[sim2real.md](../concepts/sim2real.md)、[locomotion.md](../tasks/locomotion.md)
- [Robot Simulation Scene Generation · 机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：对照结合语言生成、Real2Sim 资产重建与语义标注构建可交互仿真场景的系统方法。

## 参考来源

- [`sources/papers/lc_awesome_sim2real_2412_05789_infiniteworld-a-unified-scalable-simulat.md`](../../sources/papers/lc_awesome_sim2real_2412_05789_infiniteworld-a-unified-scalable-simulat.md) — 本条目策展摘录
- [`sources/papers/lc_awesome_sim2real_catalog.md`](../../sources/papers/lc_awesome_sim2real_catalog.md) — 列表总表
- [`sources/repos/awesome-sim2real.md`](../../sources/repos/awesome-sim2real.md)
- 论文：<https://arxiv.org/abs/2412.05789>
- [arXiv PDF](https://arxiv.org/pdf/2412.05789)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3 仿真框架（3.1-3.4）、§4.1-4.2 基准与设定

## 推荐继续阅读

- [AwesomeSim2Real 仓库](https://github.com/LongchaoDa/AwesomeSim2Real)
- [原文](https://arxiv.org/abs/2412.05789)

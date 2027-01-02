---
type: entity
tags: [paper, manipulation, bimanual, vla, hunan]
status: complete
updated: 2027-01-02
arxiv: "2609.14310"
code: https://github.com/hnuzhy/BiRoMan
related:
  - ../overview/embodied-resources-10-papers-technology-map.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/vlbiman_plus_arxiv_2609_14310.md
sources:
  - ../../sources/papers/vlbiman_plus_arxiv_2609_14310.md
  - ../../sources/blogs/wechat_embodied_station_9_papers_resources_effvla_2026-09-15.md
summary: "VLBiMan++（arXiv:2609.14310）：单次人类双臂示范拆技能 + VLA 锚定 + 轻量轨迹优化；铰接/可变形/异构双臂与扰动。"
authors:
  - "Huayi Zhou"
  - "Wei Gao"
  - "Yiyang Han"
  - "Kui Jia"
  - "Hui Huang"
---

# VLBiMan++：VLA 锚定 one-shot 双臂操作

**VLBiMan++**（[arXiv:2609.14310](https://arxiv.org/abs/2609.14310)，[代码](https://github.com/hnuzhy/BiRoMan)）——单次人类双臂示范拆技能 + VLA 锚定 + 轻量轨迹优化；铰接/可变形/异构双臂与扰动。

> 署名核对（2027-01-02）：[arXiv:2609.14310v1 作者元数据](https://arxiv.org/abs/2609.14310v1)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**单次人类双臂示范拆技能 + VLA 锚定 + 轻量轨迹优化。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLBiMan++ | VLA 锚定 one-shot 双臂操作 | 本文方法简称 |
| VLA | Vision-Language-Action | 视觉-语言-动作（若适用） |
| Sim2Real | Simulation to Reality | 仿真到真机迁移（若适用） |

## 为什么重要

- 纳入 [2026-09-15 十篇盘点](../../sources/blogs/wechat_embodied_station_9_papers_resources_effvla_2026-09-15.md) 索引。
- 公众号推荐跟踪方向之一。

## 流程总览

```mermaid
flowchart TD
    IN["输入: 任务文本描述 T + 单次人类示教 D + 新场景 S_new"] --> SEG
    subgraph DEC["§III-B 任务感知双臂分解"]
        SEG["时空轨迹分割<br/>(关键位姿检测 + 轻量人工修正, 真机回放验证)"] --> ATOM["原子技能提取<br/>(物体-末端耦合 bind 且几何一致 -> 不变段, 否则可适配段)"]
        ATOM --> ABS["状态感知技能抽象<br/>状态不变技能 S_SI / 状态条件技能 S_SC"]
    end
    subgraph ADA["§III-C 视觉-语言锚定适配"]
        VLM["VLM 场景理解: Florence-2 + SAM2 得语义掩码<br/>双目立体匹配重建点云并提升到物体级"] --> ANC["物体中心几何锚点<br/>刚体: 质心/接触点 + 图像矩主轴朝向 (Alg. 1)<br/>铰接: 功能部件锚定; 可形变: 矩形角点/线状骨架 (Alg. 2)"]
        ANC --> STA["物体状态感知适配 A(M_j, Δs_k)<br/>仅更新状态条件技能"]
    end
    subgraph COMP["§III-D 自主轨迹组合"]
        IK["渐进 IK 精炼<br/>(样条插值笛卡尔路点)"] --> COL["动态碰撞补偿<br/>(近端/垂直偏移 + 一次物理回放修正路点)"]
        COL --> EXE["执行双臂轨迹"]
        EXE --> RE["闭环重观测: |s_exec - s_plan| > ε"]
    end
    IN --> VLM
    ABS --> STA
    STA --> IK
    RE -->|触发则重新 grounding 并重组, 保留未受影响的不变技能| VLM
```

图依据：论文 §III-A 至 §III-D / Fig. 2、Fig. 3、Fig. 4、Alg. 1、Alg. 2。

## 核心原理（方法）

VLBiMan++ 要回避的成本很具体：**大规模遥操作示范 + 策略重训**。它的替代方案是把「一次人类示范」提炼成 **可复用的任务先验**，再靠视觉-语言接地做几何适配，全程 **不重训策略**：

| 步骤 | 机制 | 解决什么 |
|------|------|----------|
| **任务感知分解** | 从单次示范里切出可复用 / 需适配的技能组件 | 整段轨迹不可迁移，但其中的抓取、对齐、协同搬运等组件可以 |
| **视觉-语言接地的几何适配** | 用 VL 定位把技能组件搬到新配置 | 新物体/新摆位不必重采数据；接地质量决定迁移成败 |
| **物体状态感知适配** | 显式跟踪物体状态而非只看初始位姿 | 铰接与可变形物体的变化 **超出刚体 6-DoF 位姿**，纯位姿变换会失效 |
| **轻量轨迹优化** | 在适配后的轨迹上做低成本修正 | 保持双臂协调可靠——两臂各自可行不等于合起来可行 |

**与 VLBiMan（前作）的关系：** ++ 版的增量不在骨干，而在 **泛化边界的系统化扩张**——把「能迁移」从孤立演示，推到任务 / 物体 / 场景 / 本体 / 部署五个维度上逐级加压。

## 实验与评测

论文的评测形态是 **大量真机实验**，并按五个泛化维度逐级加压，而不是报单一基准的聚合成功率：

| 泛化维度 | 加压方式 | 这一轴真正在测什么 |
|----------|----------|--------------------|
| **任务** | 多样技能组合 + 长时序 | 组件切得对不对——切错了长序列会在衔接处崩 |
| **物体** | 未见类别、几何变化、**铰接 / 可变形** | 物体状态感知适配是否真的超出刚体位姿变换 |
| **场景** | 杂乱、遮挡、动态干扰 | VL 接地在噪声下还稳不稳（这是整条链最脆的一环） |
| **本体** | 异构双臂平台 | 任务先验是否与具体机械臂解耦 |
| **部署** | 反复外部扰动下的 **长时闭环执行** | 一次成功 ≠ 能用；这一轴最接近真实工位 |

**读数提醒：** abstract 未给聚合数字，本页也不给——报告口径为「在逐级变难的设定下保持任务成功与适配能力」。要引用具体成功率须回原文实验表。此外 one-shot 方法的成功率与 **示范质量** 强相关，不同论文的「一次示范」采集条件不同，跨工作横比意义有限。

## 与其他工作对比

> 下表只做 **定位对照**：one-shot 方法与数据驱动策略的评测设定差异极大（示范数、任务定义、本体），**不可横比成功率**。

| 对照 | 差异读法 |
|------|----------|
| **大规模遥操作 + 策略重训**（要替代的默认做法） | 数据换泛化，成本随任务数线性涨；VLBiMan++ 用 **一次示范 + 不重训** 换泛化，代价是把风险全押在 VL 接地与几何适配的正确性上 |
| [VLA 通才策略](../methods/vla.md) | 泛化来源相反：VLA 靠 **预训练权重里的先验**，换任务改语言指令；VLBiMan++ 靠 **示范里的结构先验**，换任务要新示范。前者上限高但要大数据，后者冷启动快但每类任务欠一次示范 |
| **纯刚体 6-DoF 位姿变换的 one-shot 迁移** | 最直接的前身做法：把示范轨迹按物体位姿做刚体变换。铰接/可变形物体一来就失效——object-state-aware adaptation 正是针对这一失效模式 |
| [模仿学习](../methods/imitation-learning.md)（多示范 BC） | 需要几十到几百条同任务示范才成策略；本文在 **示范预算** 这一轴上差一个量级，但不学策略参数，因而也不具备 BC 的接触细节拟合能力 |
| [双臂操作](../tasks/bimanual-manipulation.md) | 任务域入口：双臂的难点是 **两臂协调** 而非单臂精度；本文的轻量轨迹优化正是在适配后重新保证协调，读本页时应把这一步与几何适配分开评估 |

## 结论

**VLBiMan++ 的核心贡献需与重建/仿真指标分开读；开源状态为 **已开源**（截至 2026-09-15）。**

1. 先核对项目页与仓库是否已更新（尤其待发布项）。
2. 读数时区分仿真主结果与真机/feasibility 子集。
3. 交叉对比同盘点内相关工作，避免孤立引用单点数字。

## 工程实践

| 项 | 内容 |
|----|------|
| 开源 | **已开源** |
| 复现 | 若有官方仓库，从 README 环境 → 数据 → 训练/评测顺序推进 |

### 源码运行时序图

对应官方仓库 [`hnuzhy/BiRoMan@12052f3`](https://github.com/hnuzhy/BiRoMan/tree/12052f3)（入口含 `DualArmAubo/scripts_kfr/run_Data_Collect.py`、`DualArmAubo/kingFisherR/infer_kfr_v2.py` 与 `DualArmAubo/scripts_kfr/run_Real_Rollout_v2.py`）。以下按双臂实机/推理流水线展示运行时序（静态核查，未连接机械臂）：

```mermaid
sequenceDiagram
    autonumber
    actor Op as 采数与测试操作员
    participant Collect as "scripts_kfr/run_Data_Collect.py"
    participant Infer as "kingFisherR/infer_kfr_v2.py"
    participant Rollout as "scripts_kfr/run_Real_Rollout_v2.py"
    participant Arm as "auboRobotArmLinux/robotcontrol.py (双臂控制)"

    Op->>Collect: 通过 kingfisher_capture 同步采集双臂示教与相机帧
    Op->>Rollout: 启动双臂真机推理闭环脚本
    loop 控制步
        Rollout->>Arm: 读取当前双臂位姿与相机图像观测
        Rollout->>Infer: 请求 VLM 锚定与双臂协同策略推理
        Infer-->>Rollout: 返回双臂局部目标轨迹动作
        Rollout->>Arm: 下发左右臂协调运动指令
    end
```

## 局限与风险

- 结论范围以 arXiv 与项目页为准；待发布代码无法独立验数。

## 关联页面

- [十篇资源技术地图](../overview/embodied-resources-10-papers-technology-map.md)

## 参考来源

- [VLBiMan++ 论文摘录](../../sources/papers/vlbiman_plus_arxiv_2609_14310.md)
- [具身智能小站 2026-09-15 盘点](../../sources/blogs/wechat_embodied_station_9_papers_resources_effvla_2026-09-15.md)
- [arXiv PDF](https://arxiv.org/pdf/2609.14310)：已通读方法部分（实验与附录以略读为准）：§III 方法（A 问题形式化、B 任务感知双臂分解、C 视觉-语言锚定适配、D 自主轨迹组合）

## 推荐继续阅读

- 论文 PDF：<https://arxiv.org/pdf/2609.14310>

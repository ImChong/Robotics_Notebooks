---
type: entity
project_id: sunday-robotics-act1
project: https://www.sunday.ai/blog/no-robot-data
tags:
  - sunday-robotics
  - home-robot
  - mobile-manipulation
  - foundation-model
  - imitation-learning
  - data-glove
  - zero-shot
  - closed-source
institutions:
  - sunday-robotics
title: ACT-1（Sunday Robotics · 零机器人数据基础模型）
status: complete
updated: 2026-12-08
related:
  - ./sunday-robotics.md
  - ./sunday-robotics-act2.md
  - ./sunday-memo-home-beta.md
  - ../tasks/manipulation.md
  - ../tasks/loco-manipulation.md
  - ../tasks/teleoperation.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../concepts/data-flywheel.md
  - ./tidybot2.md
  - ./aloha.md
  - ../comparisons/robot-foundation-model-company-paths-2026.md
  - ../../roadmap/depth-embodied-data.md
  - ../../roadmap/depth-loco-manipulation.md
original:
  - ../../sources/blogs/sunday_act1_zero_robot_data.md
sources:
  - ../../sources/blogs/sunday_act1_zero_robot_data.md
  - ../../sources/sites/sunday-robotics.md
summary: "ACT-1（Sunday Robotics, 2025-11）是无遥操作机器人轨迹训练的第一代家用基础模型：依托与 Memo 三指手 1:1 共设计的 Skill Capture Glove 收集人类日常居家操作，经 Skill Transform（自报 90% 转化率）映射到机器人端并结合 3D 地图条件化，演示了 68 次交互清桌洗碗、未见 Airbnb 零样本迁移、叠袜与制作浓缩咖啡。"
---

# ACT-1（Sunday Robotics · 零机器人数据基础模型）

## 一句话定义

**ACT-1 是 Sunday Robotics 于 2025 年 11 月发布的第一代家用机器人基础模型，核心机制是用与 Memo 三指手 1:1 机械同构的 Skill Capture Glove 采集人类家庭日常动作，再经 Skill Transform 消除运动学与视觉域差，在不依赖遥操作轨迹的前提下训练长时程移动操作与未见家庭零样本泛化策略。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ACT-1 | Autonomous Capability Transformer 1 | Sunday 第一代零遥操作机器人基础模型（2025-11） |
| MD | Memory Developer | 佩戴 Skill Capture Glove 在真实居家环境采集数据的贡献者 |
| UMI | Universal Manipulation Interface | 无机器人手持采集范式背景（CTO Cheng Chi 博士期代表作，与 Glove 路由对照） |
| 3D Map | Three-Dimensional Environmental Map | ACT-1 在未见 Airbnb 房屋导航中作为条件输入的三维环境地图 |
| DoF | Degrees of Freedom | 自由度；Memo 与手套交互映射涉及双臂、双三指手与全身工作空间 |

## 为什么重要

1. **尝试打破「遥操作死锁」的硬件共设计路径：** 传统遥操作需先部署昂贵机器人再采数；ACT-1 把「以人类中心重造灵巧五指」反转为「让人类戴上与机器人三指手几何与传感器 1:1 对齐的手套」，将可采数主体扩展到普通美国家庭。
2. **把导航与长程灵巧操作放进同一策略叙事：** 在 130 ft+ 跨房间清桌洗碗任务与未见 Airbnb 住宅演示中，ACT-1 以 **3D 地图条件化** 替代硬编码户型记忆，展示从毫米级插杯/叠袜到米级室内移动的多尺度动作输出。
3. **奠定 ACT-2 与 Beta 的起点基线：** ACT-1 主张「零遥操作预训练」，为 2026-07 的 [ACT-2](./sunday-robotics-act2.md)（引入少量 in-house Memo 后训练与失败恢复闭环、提出 Solve 标准）提供直接前序。

## 核心信息

| 字段 | 内容 |
|------|------|
| **机构** | 周日机器人（Sunday Robotics） |
| **发布日期** | 2025-11-19（官方博客 `/blog/no-robot-data`） |
| **采数硬件** | 专利 **Skill Capture Glove**（与 Memo 三指手同构；含力传感、相机与关节电位计；Wired 报道单副约 $400） |
| **数据转化管线** | **Skill Transform**（运动学与视觉对齐；官方自报 **90%** 转化成功率） |
| **核心演示任务** | Table-to-Dishwasher（33 unique / 68 total 交互，21 物体，>130 ft）、未见 Airbnb 零样本迁移、叠袜子、意式浓缩咖啡 |
| **开源状态** | **闭源**（无公开代码、模型权重、Skill Transform 实现或数据集） |

## 核心原理

```mermaid
flowchart TB
  subgraph capture [1:1 人体采数端]
    GLOVE["Skill Capture Glove\n与 Memo 手部几何与传感 1:1 对齐"]
    MDS["美国各地 Memory Developers\n真实家庭日常任务与长尾环境"]
    MDS --> GLOVE
  end
  subgraph transform [跨域对齐]
    KIN["运动学对齐\n(消除身高与臂长差异)"]
    VIS["视觉对齐\n(人手/人臂外观 → 机器人视角)"]
    RATE["Skill Transform\n自报转化成功率 90%"]
    GLOVE --> KIN --> RATE
    GLOVE --> VIS --> RATE
  end
  subgraph train_deploy [ACT-1 模型与 Memo 执行]
    MAP["环境 3D 地图条件化"]
    MODEL["ACT-1 端到端策略\n(零遥操作机器人数据)"]
    EXEC["Memo 移动全身执行\n清桌洗碗 / Airbnb / 叠袜 / 浓缩咖啡"]
    RATE --> MODEL
    MAP --> MODEL --> EXEC
  end
```

1. **机械「甜点区」与 1:1 映射：** 团队认为全功能五指机械手难以兼顾耐用与制造成本，因此将 Memo 三指手与 Skill Capture Glove 共设计为 **几何形状、传感器布局完全一致** 的结构——兼顾易碎品轻握（单手两只高脚杯）、工具操作与拉手/细绳，并从物理源头减少手–爪运动学重定向损耗。
2. **Skill Transform 数据管线：** 针对采集者身高、臂长及视觉上「人类手臂 vs 机器人手臂」的差异，通过运动学和视觉转换消除人类特征，将原始手套片段转化为与 Memo 等价的训练序列（自报转化率 **90%**）。
3. **长时程、全身与 3D 地图条件化：** 在 Table-to-Dishwasher 中同时协调移动底盘、躯干升降与双臂；在未见 Airbnb 房屋测试中，模型接收 **3D 地图**作为条件输入以定位洗碗机和餐桌，完成房间尺度导航与桌面操作衔接。

## 工程实践

| 维度 | 实践读法 |
|------|----------|
| **开源与复现核查** | **确认未开源** — 博文页、官网与 `github.com/sunday-robotics`（仅 5 个运维 fork）均无 ACT-1 代码、权重或数据；可复现替代请参考 [ALOHA](./aloha.md) 与 [TidyBot2](./tidybot2.md) |
| **源码运行时序图** | **不适用**（闭源研究博客，未发布可运行训练/推理仓库或入口脚本） |
| **「零机器人数据」边界** | 该表述专指预训练阶段 **不使用机器人遥操作轨迹**，并非无需专用硬件——系统高度依赖定制 Skill Capture Glove 与 1:1 绑定 Memo 本体 |
| **与 ACT-2 口径衔接** | ACT-1 聚焦「人手套直接训出零样本能力」；后续 [ACT-2](./sunday-robotics-act2.md) 明确加入了少量 **in-house Memo 后训练** 来压低野外失败与提升叠衣可靠性 |

### 源码运行时序图

**不适用**：已核对官方站点或技术博客，该项目当前属于闭源研发/商业产品路线，未公开源码、权重或训练脚本。

## 局限与风险

- **未披露任务定量指标：** 除 Table-to-Dishwasher 交互计数（33/68 次、21 物体、>130 ft）与 Skill Transform **90%** 转化率外，博客未公布任何任务成功率、测试总回合数或与基线的定量对比（对比 [ACT-2](./sunday-robotics-act2.md) 的 Solve 评测缺位）。
- **转化率口径不透明：** 90% 数据转化率缺少分母规模、失败筛选规则与被丢弃长尾动作的分布说明。
- **部署前置 3D 地图：** 未见家庭零样本清桌任务显式依赖预先输入的 **3D 环境地图**，未说明建图流程、漂移容忍度及无图冷启动能力。
- **架构黑盒：** 未公布模型骨干、参数量、视觉分辨率、控制频率、训练数据集小时数与推理硬件配置，亦非同行评审论文。

## 关联页面

- [周日机器人（Sunday Robotics）](./sunday-robotics.md) — 公司总览、Memo 27-DoF 规格与 48h 数据飞轮
- [ACT-2：泛化可靠性与叠衣 Solve](./sunday-robotics-act2.md) — 后续演化：预训练缩放 + 后训练 + Solve 评测
- [Sunday Memo 家庭 Beta](./sunday-memo-home-beta.md) — 20 户真实家庭 Beta 部署实证
- [Manipulation](../tasks/manipulation.md) · [Loco-Manipulation](../tasks/loco-manipulation.md) · [Teleoperation](../tasks/teleoperation.md) — 长程移动操作与可穿戴数据采集对照
- [VLA](../methods/vla.md) · [Imitation Learning](../methods/imitation-learning.md) — 视觉–语言–动作与模仿学习方法背景
- [Data Flywheel](../concepts/data-flywheel.md) — 野外数据采集与迭代闭环概念
- [TidyBot2](./tidybot2.md) · [ALOHA](./aloha.md) — 开源移动操作与低成本示教对照
- [机器人基础模型与通用人形：公司技术路线对照（2026）](../comparisons/robot-foundation-model-company-paths-2026.md)
- [具身数据纵深路线](../../roadmap/depth-embodied-data.md) · [Loco-Manipulation 纵深路线](../../roadmap/depth-loco-manipulation.md)

## 参考来源

- [ACT-1 官方博文归档（2025-11-19）](../../sources/blogs/sunday_act1_zero_robot_data.md)
- [Sunday Robotics 官网与开源核查（2026-12-08）](../../sources/sites/sunday-robotics.md)

## 推荐继续阅读

- [ACT-1: A Robot Foundation Model Trained on Zero Robot Data（Sunday 官方博客）](https://www.sunday.ai/blog/no-robot-data)
- [Sunday Technology 规格与 Memory Developers 闭环说明](https://www.sunday.ai/technology)
- [Wired：This Home Robot Clears Tables and Loads the Dishwasher All by Itself（2025-11-19）](https://www.wired.com/story/memo-sunday-robotics-home-robot/)

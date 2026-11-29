---
type: entity
project_id: figure-portable-data-collection-us20260364774a1
project: https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/20260364774
tags: [figure-ai, patent, data-collection, wearable, teleoperation, retargeting, humanoid]
status: complete
updated: 2026-11-29
sources:
  - ../../sources/patents/us20260364774a1_figure_portable_data_collection.md
original:
  - ../../sources/patents/us20260364774a1_figure_portable_data_collection.md
related:
  - ./figure-ai.md
  - ./mimic-wearable-u1.md
  - ../tasks/teleoperation.md
  - ../methods/imitation-learning.md
  - ../methods/robot-learning-data-pipelines.md
  - ../concepts/motion-retargeting.md
  - ../../roadmap/depth-teleoperation.md
  - ../../roadmap/depth-embodied-data.md
summary: "Figure 披露可随人移动的关节臂采集装置，测得上肢动作并可离线留存或在线生成遥操作目标；US 2026/0364774 A1 是申请公布文本，未给出该装置的对照实测。"
---

# Figure 穿戴式人体示教采集 / Portable Data Collection System（US 2026/0364774 A1）

## 一句话定义

用穿戴连杆上的关节传感器、腕/躯干姿态传感器等记录操作员上肢动作，经位姿估计后可留作示教素材，或生成发给人形机器人的遥操作目标。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| IMU | Inertial Measurement Unit | 惯性测量单元，示例用在手腕和躯干 |
| DoF | Degree of Freedom | 自由度；文中的腕位姿为三平移加三转动 |
| WBC | Whole-Body Controller | 机器人端将参考动作变成执行目标的全身控制器 |
| CAN | Controller Area Network | 第 20 项所列绝对编码器的通信总线 |

## 核心信息

| 字段 | 内容 |
|---|---|
| 机构 | Figure AI 公司（Figure AI Inc.） |
| 公开号 | US 2026/0364774 A1，2026-11-19 公布 |
| 美国申请 | 19/721,441，2026-06-26 提交；首页列为 PCT/US2026/013952 的继续申请 |
| 发明人 | Victor Ragusila、Nathan Jenest、Corey Lynch、Michael Rose、Lee Magnusson |
| 一手原件 | [USPTO 公开 PDF](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/20260364774)，24 项权利要求 |

## 为什么重要

穿戴臂在机械关节上量位置，允许操作员随任务移动；与只拍第一视角视频相比，它为腕部轨迹估计提供额外的机械几何观测。它也区分了两种采集成本：只录操作员无需同期执行真机任务，若要记录机器人实际轨迹、触觉和失败恢复则需要机器人在环。

## 核心原理与方法

1. **机械输入。** 图 7A–B 的示例有躯干背架与左右连杆臂，末端可接手套。关节传感器读取装置关节位置，手套、腕/躯干 IMU 提供可选互补观测。摘要展示双臂，但独立权利要求写的是至少一臂。
2. **相对位姿而非逐关节照抄。** [0153] 指明两套机械轴未必一一对应；[0221]–[0223] 描述用几何关系、编码器与 IMU 得到相对于躯干的六自由度腕位姿。实施例偏向发送相邻时刻的变化，也列出绝对位姿选项。传感器同类型不等于坐标、自由度和量程天然一致。
3. **离线与在环两路。** 在离线路径保存示教传感量，供后续筛选、标注、对齐与训练；在遥操作路径先生成控制信息，再由机器人全身控制器处理，真机执行可以另外产生动作、状态、视频或力信号。操作员可通过暂停开关暂时停发控制信息，部分实施例配有视频回传或力反馈。
4. **分开阅读三项独立权利要求。** 第 1 项描述腕组件及末端操纵件，第 9 项描述穿戴关节采样到发送遥操作指令的延迟，第 18 项描述装置与机器人对应关节采用同类型传感器。七轴、手套和绝对编码器的具体接口分别见从属项，不是所有方案的共同前提。

## 流程总览

```mermaid
flowchart LR
    Human["操作员活动"] --> Sense["关节传感器及可选 IMU、手套"]
    Sense --> Store
    Sense --> Pose["几何变换、传感融合与腕位姿估计"]
    Pose --> Store["示教留存、筛选与训练"]
    Pose --> Gate["遥操作目标与暂停开关"]
    Gate --> Wbc["真机全身控制与执行"]
    Wbc --> Feedback["状态、视频或力信号"]
    Feedback --> Store
    Feedback --> Human
```

## 源码运行时序图

**不适用。** 公开资料可追溯上述装置及信号流；未找到该装置对应的可运行官方实现，流程图不代表已复现。

## 实验与评测

第 9 项限定**从取得关节位置信号到发送遥操作控制信息小于 20 ms**。这不能读作设备到真机动作完成的实测延迟，也不涵盖完整视频回传。说明书列举滤波、力反馈和软件算法的候选配置及目标数值；未给出可复核的量产部署、采集小时数、延迟分布、重复任务实验或对照训练结果。未证实本装置用于 Index 或某一 Helix 版本的数据采集。

## 工程实践

- 记录同步时间、左右臂与躯干坐标、标定版本、暂停事件，以及由人产生的测量、重定向目标和真机实际执行三个独立通道；不要把目标当作实际执行值。
- 将延迟拆成采样到发包、网络到达、控制器响应、反馈回传；分别测量并标出时钟基准和丢帧/重连情况。仅看权利要求中的一个时间区间不足以给闭环装置选型。
- 单独验证作业视野、手指和接触模态、穿戴工作空间及长时漂移；表示腕位姿不意味着测全身关节、地面反力或接触状态。
- **开放范围：** 可访问专利原件和附图；截至 2026-11-29，未找到对应的运行源码、制造包或公开演示数据集。申请文本不是设备商的交付承诺。

## 局限与风险

- 上臂比例和关节布局不同、穿戴背架在身体上的滑移、磁干扰与慢漂移，都会影响测量到目标的转换。应在实际工作空间里用独立位姿参考验收，不以传感器分辨率替代系统误差。
- 申请文本未提供公开数据格式或任务验证，无法据此推断数据的有效小时、跨人/跨工位复用率或工伤安全。对涉及工作场所的采集，设备可行性与人员告知、许可和隐私管理是独立问题。

## 与其他工作对比

- [mimic wearable U1](./mimic-wearable-u1.md)：官方将与目标手的运动学、范围和感知对齐放在采集硬件侧。本申请则明确写出穿戴机械轴和机器人机械轴存在差异，说明书使用几何关系做转换。
- [HandUMI](./handumi.md)：以手持平行夹爪采集为入口，提供校准、转换与回放工具；此申请重点是穿戴关节链与可选在线遥操作，未公开同等可运行工具链。

## 结论

这份一手资料解释了如何把人的上肢动作变成可训练信号：先量穿戴机械链，再完成坐标转换和数据分层；是否能扩展到产线、取代其他采集方案或提高策略成功率，仍需实测。

## 关联页面

- [Figure AI](./figure-ai.md)
- [机器人遥操作](../tasks/teleoperation.md)
- [模仿学习](../methods/imitation-learning.md) — 由示教轨迹生成训练监督，不把人体传感量直接当机器人执行标签。
- [机器人学习数据管线](../methods/robot-learning-data-pipelines.md) — 将采集、重定向和真机执行按不同通道归档。
- [动作重定向](../concepts/motion-retargeting.md)
- [遥操作纵深路线](../../roadmap/depth-teleoperation.md) · [具身数据纵深路线](../../roadmap/depth-embodied-data.md)

## 参考来源

- [USPTO 公布文本归档与权利要求导读](../../sources/patents/us20260364774a1_figure_portable_data_collection.md)

## 推荐继续阅读

- [USPTO 原件：图 6、图 21–22 及权利要求 1–24](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/20260364774)
- [Figure 的 Index 官方介绍](https://www.figure.ai/news/introducing-index)（不同采集项目，不能作为此装置实证）

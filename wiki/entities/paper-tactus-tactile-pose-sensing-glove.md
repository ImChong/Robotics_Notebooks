---
type: entity
tags:
  - paper
  - cross-embodiment
  - manipulation
status: complete
updated: 2026-12-12
arxiv: "2610.39076"
project_id: tactus-tactile-pose-sensing-glove
related:
  - ../overview/senlanke-weekly-2026-10-26-30-manipulation-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
original:
  - ../../sources/papers/tactus-tactile-pose-sensing-glove_arxiv_2610_39076.md
sources:
  - ../../sources/papers/tactus-tactile-pose-sensing-glove_arxiv_2610_39076.md
  - ../../sources/blogs/wechat_senlanke_weekly_manipulation_2026-10-26_30.md
summary: "Tactus：用于自然灵巧操作数据采集的触觉与姿态感知手套（arXiv:2610.39076）：提出织物集成式传感手套，结合电容触觉阵列与 IMU 姿态跟踪。系统包含 47 个触觉传感位置和 16 个六轴 IMU，并提供跨设备标定流程。在操作过程中，指尖关键点相对误差约 11.0 mm，可用于接"
---

# Tactus：用于自然灵巧操作数据采集的触觉与姿态感知手套

**Tactus**（*Tactus: Tactile & Pose Sensing Glove for Natural Dexterity Data Collection*，[arXiv:2610.39076](https://arxiv.org/abs/2610.39076)）收录于 senlanke「具身运控lab」10-26–10-30 前沿论文动态（Manipulation）。本页依据**周报条目 + arXiv 摘要页**整理，流程图依据论文方法部分（见参考来源），未逐页核对实验数字；指标与结论以论文为准。

## 一句话定义

**Tactus：用于自然灵巧操作数据采集的触觉与姿态感知手套——提出织物集成式传感手套，结合电容触觉阵列与 IMU 姿态跟踪。系统包含 47 个触觉传感位置和 16 个六轴 IMU，并提供跨设备标定流程。在操作过程中，指尖关键点相对误差约 11.0 mm，可用于接触感知机器人策略的数据采集。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作模型 |
| IL | Imitation Learning | 模仿学习 |

## 为什么重要

- 周报所述待解决的问题：人类灵巧操作示范需要准确的手部姿态和接触力信息，但相机在手物遮挡时难以恢复姿态，传统传感手套又可能影响自然抓取动作。

## 流程总览

```mermaid
flowchart TD
  subgraph 触觉["触觉信号链"]
    A["电容式触觉传感器 (共 47 个位置)<br/>原始信号"] --> B["工厂标定: 气囊腔 + 弹性膜施压<br/>逐传感器三次传递函数 Y = A(X-B)^3 + C"]
    B --> C["压力 × 面积, 聚合指尖各单元得到力"]
    C --> D["每次佩戴的在线标定: 指尖对参考传感器施法向力<br/>单一缩放因子 α (Y = αX)"]
    D --> E["校准后的指尖力"]
  end
  subgraph 位姿["手部位姿链"]
    F["16 个 6 轴 IMU, 200 Hz<br/>每指 3 个 + 手背 1 个根参考"]
    G["第一视角视频 → ResNet 手部位姿网络<br/>回归 26 自由度位姿"]
    F --> H["CV+IMU 扩展卡尔曼滤波 EKF 融合<br/>实时"]
    G --> H
    F --> I["AVI-HT 深度学习融合<br/>IMU token 与全局视觉 token 层级交叉注意力, 实时"]
    G --> I
    I --> J["离线全序列非线性优化求解器<br/>精化轨迹, 用于数据集质量整理"]
  end
  E --> K["与手部位姿同步的灵巧操作数据"]
  H --> K
  I --> K
  J --> K
```

图依据：论文 §III-A/B（传感器与 IMU 布局）、§IV-A 触觉标定流程、§IV-B 手部位姿跟踪流程、Fig.1/6

## 核心机制

薄型 3D 针织把电容触觉贴合到指端和其他关键表面，指尖是 4×2 阵列；另用相机与稀疏 IMU 融合估计姿态，在线与离线长序列求解是不同工作点。

## 源码运行时序图

**不适用**：arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布），无可对齐的官方代码流程。

## 实验与评测

表 II 是 5 位参与者、23 项任务的组内研究，Tactus 相对徒手中位/汇总完成用时比 1.06、任务成功 100%，徒手亦为 100%；未说明使用同数据训练机器人后的收益。表 I、III–V 的触觉和手部姿态证据与该任务成绩分开。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **同周对照** | 见 [Manipulation周报技术地图](../overview/senlanke-weekly-2026-10-26-30-manipulation-technology-map.md)，按方向浏览同期论文 |
| **开源状态** | arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布） |

## 结论

**Tactus：用于自然灵巧操作数据采集的触觉与姿态感知手套。**

1. 本页是入库级摘要，复现前请核对论文正文、附录与代码仓库。
2. 指标须连同实验条件解读。
3. 关注 arXiv 版本更新与代码发布。

## 工程实践

按会话归零并记录不同佩戴者和不同手套的标定；分别报告手套自身对操作的影响、触感标定的误差及遮挡时骨架误差，不能用单一任务成功率代替。

## 局限与风险

小规模用户研究及所选任务不足以外推每种人手、织物磨损或日常任务；视觉/IMU 的遮挡应按离线及实时配置分别比较，不把手套原型当成已开放的大规模机器人训练数据。

## 关联页面

- [senlanke-weekly-2026-10-26-30-manipulation-technology-map](../overview/senlanke-weekly-2026-10-26-30-manipulation-technology-map.md)
- [manipulation](../tasks/manipulation.md)
- [vla](../methods/vla.md)

## 参考来源

- [tactus-tactile-pose-sensing-glove_arxiv_2610_39076.md](../../sources/papers/tactus-tactile-pose-sensing-glove_arxiv_2610_39076.md)
- [wechat_senlanke_weekly_manipulation_2026-10-26_30.md](../../sources/blogs/wechat_senlanke_weekly_manipulation_2026-10-26_30.md)
- [arXiv:2610.39076](https://arxiv.org/abs/2610.39076)
- [arXiv PDF](https://arxiv.org/pdf/2610.39076)：已通读方法部分（实验与附录以略读为准）：系统设计（§III）与信号建模（§IV-A 触觉标定、§IV-B 位姿跟踪）；评测与应用部分（§V–§VI）仅概览，未逐表核对

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.39076)

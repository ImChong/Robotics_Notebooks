---
type: entity
tags:
  - paper
  - benchmark
  - anomaly-detection
  - manipulation
  - video
status: complete
updated: 2027-01-02
arxiv: "2609.17843"
related:
  - ../tasks/manipulation.md
  - ../methods/imitation-learning.md
  - ./paper-pointzero.md
  - ../concepts/safety-filter.md
  - ../overview/constraint-control-11-papers-technology-map.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ../queries/robot-perception-stack-selection-loop.md
original: ../../sources/papers/robovad_arxiv_2609_17843.md
sources:
  - ../../sources/papers/robovad_arxiv_2609_17843.md
  - ../../sources/sites/robovad.md
  - ../../sources/blogs/wechat_embodied_station_11_papers_constraint_control_2026-09-20.md
summary: "RoboVAD（arXiv:2609.17843）：1,078 episode、5 类任务、5 类异常、2 视角；跨域未见任务为测试重点；最难设置下所有方法帧级 micro-AUC 均低于 70%。"
authors:
  - "Alexandru-Bogdan Dura"
  - "Sebastian Balmus"
  - "Radu Tudor Ionescu"
---

# RoboVAD：跨任务与异常类型的机械臂视频评测

**RoboVAD**（*RoboVAD: A Large Cross-Domain Evaluation Benchmark for Anomaly Detection in Robotic Arm Manipulation Videos*，[arXiv:2609.17843](https://arxiv.org/abs/2609.17843)，[项目页](https://zenodo.org/records/22754659)）由 ICI Bucharest 和布加勒斯特大学作者提出，最初收录线索来自 [具身智能小站 11 篇盘点](../../sources/blogs/wechat_embodied_station_11_papers_constraint_control_2026-09-20.md)（2026-09-20）。

> 署名核对（2027-01-02）：[arXiv:2609.17843v1 作者元数据](https://arxiv.org/abs/2609.17843v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**1,078 episode、5 类任务、5 类异常、2 视角；跨域未见任务为测试重点；最难设置下所有方法帧级 micro-AUC 均低于 70%。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VAD | Video Anomaly Detection | 视频异常检测 |
| AUC | Area Under Curve | ROC 曲线下面积 |
| OOD | Out-of-Distribution | 分布外/未见任务域 |
| AD | Anomaly Detection | 异常检测 |

## 为什么重要

- 机械臂异常检测常被单一任务/视角限制；跨域泛化缺口需要统一基准暴露。
- 开源结论：论文公开并指向 Zenodo 数据记录；本次未核实下载文件或可运行实现。
- 与 [11 篇技术地图](../overview/constraint-control-11-papers-technology-map.md) 中同类工作可横向对照。

## 流程总览

```mermaid
flowchart TD
    A["机械臂操作视频 episode<br/>(一或两路相机)"] --> B["Farnebäck 稠密光流<br/>u, v, 运动幅值 m, 双相机通道拼接 (6 通道 clip)"]
    B --> C["共享 3D 卷积骨干"]
    subgraph SSL["FlowJigsaw-SSL (仅正常数据, 多任务自监督)"]
        C --> D1["时间箭头预测 (AoT)"]
        C --> D2["运动不规则检测 (MI)"]
        C --> D3["图像块修复 (IP, 4×4 网格遮 25%)"]
        D1 --> E["三项分数归一化后平均 → clip 异常分"]
        D2 --> E
        D3 --> E
    end
    subgraph SUP["FlowJigsaw-Supervised (正常 + 已见异常类别)"]
        C --> F["二分类头: 正常 / 异常<br/>class-weighted focal loss"]
    end
    E --> G["重叠 clip 分数在帧上平均 → 帧级异常分"]
    F --> G
    G --> H["帧级 AUC 评测<br/>(in-domain / cross-anomaly / cross-task / cross-task+anomaly)"]
```

图依据：论文 §IV（作者提出的 FlowJigsaw-SSL / FlowJigsaw-Supervised，式 1–4）；本页主体为基准，图仅覆盖论文自述的检测方法

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.17843](https://arxiv.org/abs/2609.17843) |
| **开源** | 论文链接 Zenodo 数据记录；未确认下载或可运行实现 |
| **要点** | 大规模跨域机械臂操作视频；正常/异常 episode 标注；强调未见任务域迁移评测。 |
| **文内指标** | 1,078 episodes；5 tasks × 5 anomaly types × 2 cameras；最难 split 全部方法 micro-AUC < 70%。 |

## 源码运行时序图

**不适用**（未核实可运行的官方实现，不把论文流程图当作源码时序）。


## 实验与评测

- 1,078 episodes；5 tasks × 5 anomaly types × 2 cameras；最难 split 全部方法 micro-AUC < 70%。
- **表 II（帧级 AUC）：** 域内 FlowJigsaw-Sup. 的 micro 为 94.6%；只换异常时 SSL 为 79.6%；任务与异常双未见时最高 micro 是 SSL 的 67.4%，最高 macro 则是 UR-DMU 的 71.9%。不能把“双未见均不到 70%”扩写成所有指标均低于 70%。
- **表 III（同模型消融）：** 双未见时，监督模型用 RGB 为 35.1%、光流为 66.7%（micro）；论文测试的运动表征有收益，但不代表实时报警已验收。

## 工程实践

作者用 SO-ARM101 和 LeRobot 主从遥操作采集，两个固定视角为 1080p/30 FPS。拆分必须按回合把两个视角一起保留：三项立方体操作是源任务，倒米与套环留作未见测试；碰撞与放置失败进入测试集合。一个回合可发生多个异常且仍完成任务，所以应保留帧区间标签，不以最终成功否定中途异常。论文在 620,979 帧中标出 1,570 个异常事件。

## 局限与风险

仅单平台和桌面场景，论文评估离线帧级判别，没有对报警提前量、误停或在线恢复做闭环验证。工程验收需另设误报频率、事件到报警的延迟和可恢复性，不能把 AUC 当安全保证。

## 与其他工作对比

- 横向索引见 [11 篇技术地图](../overview/constraint-control-11-papers-technology-map.md)；与同 arXiv 节点不重复造页。

## 结论

**RoboVAD 表明机械臂视频异常检测在跨域设置下仍远未解决；适合作为方法选型与泛化下限对照。**

1. 开源边界：论文已公开；数据记录和实现按上文核查状态解读。
2. 核心机制：大规模跨域机械臂操作视频；正常/异常 episode 标注；强调未见任务域迁移评测。
3. 部署前核对任务协议与硬件条件，勿直接横比公众号摘录数字。

## 关联页面

- [manipulation](../tasks/manipulation.md)
- [imitation-learning](../methods/imitation-learning.md)
- [paper-pointzero](./paper-pointzero.md)
- [safety-filter](../concepts/safety-filter.md)
- [embodied-eval-benchmark-selection-loop](../queries/embodied-eval-benchmark-selection-loop.md) — 跨域未见任务 split 上所有方法帧级 micro-AUC < 70%，是该闭环第 ③ 层「均值成功率的陷阱」与第 ④ 层「评测结论能否外推」的异常检测侧对照
- [robot-perception-stack-selection-loop](../queries/robot-perception-stack-selection-loop.md) — 2 视角 RGB 视频帧级判异，属该闭环第 ② 层「2D 检测/分割选型」的评测入口：跨域掉点说明域内高分不等于换任务/换视角仍可用

## 参考来源

- [robovad_arxiv_2609_17843.md](../../sources/papers/robovad_arxiv_2609_17843.md)
- [wechat_embodied_station_11_papers_constraint_control_2026-09-20.md](../../sources/blogs/wechat_embodied_station_11_papers_constraint_control_2026-09-20.md)
- [arXiv:2609.17843](https://arxiv.org/abs/2609.17843)
- [arXiv v1 全文](https://arxiv.org/html/2609.17843v1)


## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.17843)
- [项目页](https://zenodo.org/records/22754659)


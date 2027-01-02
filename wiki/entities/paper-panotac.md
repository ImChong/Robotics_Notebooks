---
type: entity
project_id: panotac
tags:
  - paper
  - tactile
  - dexterous
status: complete
updated: 2027-01-02
arxiv: "2611.03520"
project: https://panotac.github.io/
related:
  - ../methods/robotic-manipulation-systems.md
  - ../tasks/manipulation.md
  - ../concepts/tactile-sensing.md
  - ../concepts/contact-rich-manipulation.md
  - ../concepts/dexterous-kinematics.md
  - ../overview/embodied-station-2026-11-04-57-papers-technology-map.md
original: ../../sources/papers/panotac_arxiv_2611_03520.md
sources:
  - ../../sources/papers/panotac_arxiv_2611_03520.md
  - ../../sources/sites/panotac.md
  - ../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md
summary: "PanoTac（arXiv:2611.03520）：每个触觉单元同时提供法向与两轴剪切响应，形成稠密三轴触觉；通过试管准备、舀取和倾倒任务检验接触几何与力线索，区别于只做压力检测。"
authors:
  - "Binglin Andre Wang"
  - "Xiaole Alex Jiang"
  - "Zicheng Teng"
  - "Xinqi Liu"
  - "Yunzhu Li"
  - "Lerrel Pinto"
  - "Zichen Jeff Cui"
  - "Binghao Huang"
---

# PanoTac（arXiv:2611.03520）

**PanoTac**（*PanoTac: A Dense Three-Axis Tactile Sensor for Robust Touch-Centric Manipulation*，[arXiv:2611.03520](https://arxiv.org/abs/2611.03520)，[项目页](https://panotac.github.io/)）来自 [具身智能小站 2026-11-04 盘点](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)，属「触觉与灵巧操作」组。

> 署名核对（2027-01-02）：[arXiv:2611.03520v2 作者元数据](https://arxiv.org/abs/2611.03520v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**每个触觉单元同时提供法向与两轴剪切响应，形成稠密三轴触觉；通过试管准备、舀取和倾倒任务检验接触几何与力线索，区别于只做压力检测。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PanoTac | PanoTac: A Dense Three-Axis Tactile Sensor for Robust Touch-Centric Manipulation | 本文方法 / 基准的简称 |

## 为什么重要

- 让触觉同时看到接触位置与剪切。
- 开源结论：**项目页未列 GitHub**（步骤 2.5，2026-11-04）。项目页 HTTP 200，未见明确代码链接。
- 同期同组工作见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.03520](https://arxiv.org/abs/2611.03520) |
| **开源** | **项目页未列 GitHub** |
| **要点** | 每个触觉单元同时提供法向与两轴剪切响应，形成稠密三轴触觉；通过试管准备、舀取和倾倒任务检验接触几何与力线索，区别于只做压力检测。 |
| **文内指标** | 以下判断以固定版本原文为准，协议与数字列于对比小节。 |

### 方法流程图

```mermaid
flowchart LR
    A["物体接触交互"] --> B["稠密三轴触觉传感器 (法向 + 两轴剪切响应)"]
    B --> C["接触几何位置与三轴力线索表征"]
    C --> D["以触觉为中心的操作 (试管准备/舀取/倾倒)"]
```

## 源码运行时序图

**不适用（项目页未列 GitHub）** — 项目页 HTTP 200，未见明确代码链接。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 以下判断以固定版本原文为准，协议与数字列于对比小节。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

表 III 每策略每任务有 20 次测试、各条件 10 次；PanoTac 三项完整任务宏平均 91.7%，纯视觉 45.0%。表内各阶段是用所有试次作分母，非到达该阶段后条件成功率。

- 横向索引见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**让触觉同时看到接触位置与剪切：每个触觉单元同时提供法向与两轴剪切响应，形成稠密三轴触觉；通过试管准备、舀取和倾倒任务检验接触几何与力线索，区别于只做压力检测。**

1. 开源边界：**项目页未列 GitHub** — 项目页 HTTP 200，未见明确代码链接。
2. 核心机制：每个触觉单元同时提供法向与两轴剪切响应，形成稠密三轴触觉；通过试管准备、舀取和倾倒任务检验接触几何与力线索，区别于只做压力检测。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

先做不同压入位置和负载下的重复性标定，再按传感模态分别消融。试管、舀粮和倒盐对应的接触难点不能用一个阶段分数互换。

## 局限与风险

磁力计对铁磁物体和环境磁场敏感；现有外形面向平行夹爪，不等于已在灵巧手内转动物体。

## 关联页面

- [tactile-sensing](../concepts/tactile-sensing.md)
- [contact-rich-manipulation](../concepts/contact-rich-manipulation.md)
- [dexterous-kinematics](../concepts/dexterous-kinematics.md)
- [embodied-station-2026-11-04-57-papers-technology-map](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)
- [Robot Sensor Interface and Integration · 机器人传感器接口与集成](../methods/robot-sensor-integration.md)：提出每个触觉单元同时输出法向与两轴剪切响应的稠密三轴触觉传感器，服务机器人操作中的多轴力觉集成。
- [Manipulation](../tasks/manipulation.md)：通过试管准备、舀取与倾倒等接触密集型实验检验三轴触觉提供的接触几何与剪切力信息对精细操作的支撑作用。

## 参考来源

- [panotac_arxiv_2611_03520.md](../../sources/papers/panotac_arxiv_2611_03520.md)
- [wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)
- [arXiv:2611.03520](https://arxiv.org/abs/2611.03520)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.03520)
- [项目页](https://panotac.github.io/)

---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2027-01-02
arxiv: "2203.06972"
summary: "iCub3 Avatar System：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_icub3-avatar-system-enabling-remote-fully-immers.md
sources:
  - ../../sources/papers/humanoid_pnb_icub3-avatar-system-enabling-remote-fully-immers.md
related:
  - ../overview/paper-notebook-category-07-teleoperation.md
  - ../overview/humanoid-paper-notebooks-index.md
authors:
  - "Stefano Dafarra"
  - "Ugo Pattacini"
  - "Giulio Romualdi"
  - "Lorenzo Rapetti"
  - "Riccardo Grieco"
  - "Kourosh Darvish"
  - "Gianluca Milani"
  - "Enrico Valli"
  - "Ines Sorrentino"
  - "Paolo Maria Viceconte"
  - "Alessandro Scalzo"
  - "Silvio Traversaro"
  - "Carlotta Sartore"
  - "Mohamed Elobaid"
  - "Nuno Guedelha"
  - "Connor Herron"
  - "Alexander Leonessa"
  - "Francesco Draicchio"
  - "Giorgio Metta"
  - "Marco Maggiali"
  - "Daniele Pucci"
---

# iCub3 Avatar System

**iCub3 Avatar System: Enabling Remote Fully-Immersive Embodiment of Humanoid Robots** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：07_Teleoperation）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

> 署名核对（2027-01-02）：[arXiv:2203.06972v2 作者元数据](https://arxiv.org/abs/2203.06972v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

iCub3 Avatar System 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 深读笔记写出来之前，这里只保留分类位置与原文入口；系统架构见下方「流程总览」，不含实验结论。

## 流程总览

```mermaid
flowchart LR
    subgraph OP["操作者侧 (Genoa)"]
        W["穿戴设备<br/>VIVE 头显 + 面部追踪 + trackers<br/>SenseGlove 触觉手套<br/>iFeel 触觉服 / 鞋 · Virtualizer 跑台"]
        RT["Retargeting 重定向<br/>操作（上肢 IK）· 行走 · 语音 · 表情"]
    end
    subgraph NET["通信层"]
        Y["YARP 对等通信 + OpenVPN<br/>连接两个局域网"]
    end
    subgraph AV["Avatar：iCub3"]
        CT["分层 Robot control<br/>外层规划 → 内层控制，逐层生成下层参考"]
        SE["机器人传感<br/>相机 · 麦克风 · F/T · 触觉皮肤"]
    end
    W --> RT
    RT -- "参考指令" --> Y
    Y --> CT
    SE -- "测量" --> Y
    Y -- "Feedback 反馈" --> FB["操作者反馈<br/>视觉 · 听觉 · 触觉 · 重量"]
    FB --> W
```

图依据：论文 Materials and Methods（Fig.7 总体架构：teleoperation 的 retargeting + control，teleperception 的 measurements + feedback）

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 07_Teleoperation |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/07_Teleoperation/icub3-avatar-system-enabling-remote-fully-immers` |
| arXiv | <https://arxiv.org/abs/2203.06972> |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页把 iCub3 Avatar System 登记为「远程全沉浸具身」这条遥操作路线下的待读条目，实质内容待深读补齐。**

- 页面上最有价值的信息其实是硬件演化线：[ergoCub Shared Embodied Intelligence](./paper-ergocub-shared-embodied-intelligence.md) 是自 iCub3 优化出的人因协作整机。
- 深读笔记未撰写，沉浸式 avatar 的传感、反馈通道与延迟指标都不在本页，不能据此评估系统表现。
- 分类为 **07_Teleoperation**，现阶段按分类页与总索引做交叉检索即可；细节请回到 arXiv 原文。

## 与其他工作对比

- 与 [paper-notebook-category-07-teleoperation](../overview/paper-notebook-category-07-teleoperation.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类页：[paper-notebook-category-07-teleoperation](../overview/paper-notebook-category-07-teleoperation.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)
- 同族硬件演化：[ergoCub Shared Embodied Intelligence](./paper-ergocub-shared-embodied-intelligence.md) — 自 iCub3 优化出的人因协作整机（*Nat Mach Intell* 2026）

## 关联页面

- [GMR 动作重定向](../methods/motion-retargeting-gmr.md)：对照跨本体运动映射。
- [遥操作](../tasks/teleoperation.md)：了解操作员与机器人之间的接口。

## 参考来源

- [humanoid_pnb_icub3-avatar-system-enabling-remote-fully-immers.md](../../sources/papers/humanoid_pnb_icub3-avatar-system-enabling-remote-fully-immers.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- 论文：<https://arxiv.org/abs/2203.06972>
- [arXiv PDF](https://arxiv.org/pdf/2203.06972)：已通读方法部分（实验与附录以略读为准）：Material and Methods（Avatar、Robot control、Communication layer、Operator system 及各 retargeting / feedback interfaces）；补充材料中的控制与 IK 推导未读

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)

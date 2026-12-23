---
type: entity
title: "SIMON：智能体自改进的人形运动合成 / Do as SIMON Says"
project_id: paper-simon-agentic-humanoid
arxiv: "2612.35514"
project: https://simon-agentic-humanoid.github.io/
venue: "arXiv 2026"
status: draft
updated: 2026-12-23
summary: "SIMON通过编码智能体生成50Hz全身参考程序、HERO-S物理跟踪验证、失败诊断以及可迁移技能和经验文件，逐步提高人形机器人运动合成。"
tags: [paper, humanoid, loco-manipulation, agentic-robot, motion-generation]
original:
  - ../../sources/papers/simon_arxiv_2612_35514.md
sources:
  - ../../sources/papers/simon_arxiv_2612_35514.md
  - ../../sources/sites/simon-agentic-humanoid-project.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../methods/robot-motion-retargeting-workflow.md
  - ./paper-colm-humanoid.md
---

# SIMON：智能体自改进的人形运动合成

[论文](https://arxiv.org/abs/2612.35514) · [项目页](https://simon-agentic-humanoid.github.io/) · [作者技术博客](https://runpeidong.web.illinois.edu/blog/simon/index.html)

| 字段 | 内容 |
|---|---|
| 作者 | Runpei Dong、Xialin He、Saurabh Gupta、C. Karen Liu |
| 机构 | UIUC、Amazon FAR、Stanford University |
| 版本 | 2026-12-21，arXiv v1 |

## 一句话定义

SIMON让编码智能体编写可编辑的全身运动程序，借冻结的物理跟踪器验证和诊断失败，将成功修订积累成文本经验与程序技能。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| RSI | Recursive Self-Improvement | 递归式自我改进 |
| FK | Forward Kinematics | 正运动学 |
| FSQ | Finite Scalar Quantization | 运动token量化 |
| IL | Imitation Learning | 学习视觉规划器 |

## 为什么重要

任务能否完成与是否能定位失败是两个问题。SIMON 将世界坐标中的运动参考与真实执行差异作为编程智能体反馈，而非只看终局分数。

## 核心原理

- 输入文本任务、起始场景几何与验证规则；生成50Hz程序，控制6D根参考和29个身体关节，并输出手指参考。仿真和真机具有不同的可观测性。
- HERO-S是预训练冻结跟踪器。参考10帧730维经FSQ为64维token，本体930维历史、末端残差和全局底座展望残差绕开token编码直接输入解码器，控制29个关节；跟踪50Hz、仿真物理500Hz。
- 物理验证器输出成功/失败以及状态、接触和参考偏差；编码智能体更新局部轨迹日志、最佳程序与可迁移的经验及参数化技能。可编译为SIMON-Gen，不在数据生成时每次调用LLM。
- SIMON Planner另一分支从约60万段验证数据学习独立5Hz视觉规划器，不能与原始在线代码代理或HERO-S控制频率混淆。

## 流程总览

```mermaid
flowchart LR
  A["任务/场景/评分规则"] --> B["编码智能体生成程序"]
  B --> C["50Hz全身运动参考"]
  C --> D["冻结HERO-S跟踪器"]
  D --> E["仿真或真机执行"]
  E --> F["物理验证与诊断"]
  F --> G["文本经验和程序技能"]
  G --> B
  G --> H["编译生成器与仿真数据"]
  H --> I["训练视觉规划器"]
```

## 评测与指标

| 协议 | 结果 | 条件 |
|---|---|---|
| 在线程序合成，1856仿真场景 | 单会话98.4%，八会话100% | 4h/组、最多10次/场景、特权几何 |
| SIMPLE | 89/90 agent-free、90/90在线 | 离线开发后封闭测试布局 |
| HumanoidDojo | 48.3% | 48h训练划分探索、40任务各20随机起点；跟踪器读取仿真根位姿 |
| 独立视觉Planner真机 | 53/60 | 导航与搬箱；不是在线LLM生成 |
| 真机现场代码迭代 | 36/60 | 六任务各10次计分，另有暖身和未计分试验 |

## 与其他工作对比

[CoLM](./paper-colm-humanoid.md)通过文本与物体空间约束扩散生成运动参考，再逐条训练跟踪器；SIMON通过程序生成并冻结底层跟踪参数，迭代可迁移的代码与文本知识。

## 工程实践与局限

从物理诊断中分开记录参考误差、局部跟踪误差和世界坐标漂移，不能把所有失败都归因于上层规划。视觉规划器训练与特权程序合成有不同数据和结果口径。论文中的在线任务迭代含分钟级编码与验证，不是每控制步运行大模型。

### 源码运行时序图

**不适用**：官网列出的仓库与模型合集分别返回404、401，尚未取得可运行实现。未执行仿真/硬件；PDF全文已取得，但详细附录及配套博客尚未逐条通读，保留草稿状态。

## 结论

SIMON 将验证后的代码与经验复用用于人形移动操作，与共享的冻结全身控制器形成层级分工。不能以从空知识开始的实验推断不存在预训练组件。

## 关联页面

- [全身动作跟踪](../methods/whole-body-motion-tracking.md)
- [动作重定向流程](../methods/robot-motion-retargeting-workflow.md)
- [CoLM](./paper-colm-humanoid.md)
- [移动操作纵深](../../roadmap/depth-loco-manipulation.md)

## 参考来源

- [论文归档](../../sources/papers/simon_arxiv_2612_35514.md)
- [项目与博客归档](../../sources/sites/simon-agentic-humanoid-project.md)

## 推荐继续阅读

先读表I、III、IV与附录A/B/C，区分合成特权信息、控制器内部本体输入和实机部署条件。

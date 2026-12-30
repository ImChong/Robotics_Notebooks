---
type: entity
project_id: obs2act
arxiv: "2612.40783"
tags: [paper, agentic, manipulation, perception, rsi, fudan]
status: complete
updated: 2026-12-29
summary: "Obs2Act 通过子任务 Blackboard 记录，将失败归因路由至可验证感知工具或文本经验，两库共同进化并冻结部署。"
original:
  - ../../sources/papers/obs2act-arxiv-2612-40783.md
sources:
  - ../../sources/papers/obs2act-arxiv-2612-40783.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/agent-tool-use-interface.md
  - ../methods/agentic-manipulation-policies.md
  - ../../roadmap/depth-agentic-robotics.md
---

# Obs2Act：感知工具与任务经验共同进化

## 一句话定义

冻结多模态执行模型，把多轮执行的重复感知计算编译为自校验工具，把任务前置条件和策略写成文本经验，利用结构化执行证据迭代两者，而非后训练策略参数。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| VLM | Vision-Language Model | 多模态执行与诊断 |
| RGB-D | Red Green Blue and Depth | 颜色与深度观测 |
| TCP | Tool Center Point | 工具中心点 |
| VLA | Vision-Language-Action | 可作为冻结执行技能 |
| SR | Success Rate | 任务成功率 |

## 为什么重要

单纯把失败写成经验并不能纠正感知数学错误；单纯修复感知工具也不能纠正上游任务前置条件，或应对控制回合之间快速发生的滑移。

| 核心信息 | 内容 |
|---|---|
| 机构 | 复旦大学可信具身智能研究院（Institute of Trustworthy Embodied AI, Fudan University） |
| 版本 | arXiv v1，2026-12-24 |
| 平台 | Flexiv Rizon、腕部 RealSense D435、内置力传感；RoboDojo、UniVTAC |
| 开放状态 | 论文可读；未核实独立官方代码、权重或数据 |

## 核心原理

1. 冻结执行器依任务划分子任务，从全局/任务经验取前置条件。可选工具直接计算机器人坐标、法向、插入轴等；没有工具时组合分割、深度和反投影。动作后重新观察并核验。
2. Blackboard 每子任务保存五元组：目标 g，关键观测及提取测量 O，解释与决策 D，工具实参/结果和物理动作 A，核验和物理结果 Y。下游不传完整图像对话历史，保留可复查的状态和时间依据。
3. GPT-6 Astra 以回顾记录及总体结果形成可检验的根因假设：合并重复调用、修正工具缺陷、将计划/前置条件不足沉淀为经验。感知工具输入传感数据和查询，输出 action-ready 量与有效性报告（置信、内点数、失败原因）。
4. 工具替换前须无接口/运行错误并解决目标故障，或成本下降且成功不降；否则保留上一版本。USB 工具先检测不共面深度集，再在工具内部剔除槽内点并重估，最后只在内点不足时重采。三轮后冻结，随实时相机参数重新计算而不是记住像素位置。

## 流程总览

```mermaid
flowchart TD
  I["指令与实时视觉、触觉、力"] --> V["冻结执行模型与子任务"]
  T["工具库"] --> V
  M["经验记忆"] --> V
  V --> C["工具输出和有效性报告"]
  C --> A["动作与核验"]
  A --> B["Blackboard 逐子任务记录"]
  B --> V
  B --> R["回顾根因与候选改进"]
  R --> G["工具验证门"]
  G --> T
  R --> M
```

## 实验结果与基线对比

| 条件 | 结果（作者报告） |
|---|---|
| 真机三任务，Astra low，RPent vs Obs2Act | 8/15→14/15，+40pp |
| USB 插入真机 | 0/5→4/5；每试验 token 1.89M→2.64M |
| 全部试验在线均值 | 每次1.83M→1.78M，约−2.7%；全部 token 除成功数3.43M→1.91M，−44.3% |
| 早餐移相机/移物 | 2/5→5/5、4/5→5/5 |
| RoboDojo 5任务各3布局 | 5/15→8/15，叠碗2/3→1/3、放瓶1/3→0/3 |
| UniVTAC 冻结几何工具 | 合并基线14/20 vs 本方法8/10；有效试验平均0.91M→0.68M tokens |
| UniVTAC 轻模型触觉插入 | Qwen3.8 Flash Next 0/5→3/5 |
| 离线7检查点故障归因 | 当前3图2/7；加 Blackboard 7/7，完整历史10图7/7；92,453 vs 582,069 tokens |

## 结论

把即时判断可复用的几何计算与策略经验分开能改善细粒度操作，但尚未成为高频触觉伺服。

- 评估吞吐时同时报告每次尝试消耗、总成功数及每成功摊销成本。
- 记录观测来源、时间与核验结果，避免只传模型生成的文字成功宣告。
- 工具返回有效性和失败原因，独立验证再替换。
- 快速扰动由高频反馈控制处理；任务级推理不得代替控制环。

## 工程实践

建议先做离线几何回放：五个合成截面点 (x,z) mm 为 (-20,500), (-10,500), (0,500), (10,520), (20,500)。普通最小二乘斜率0.20，表面倾角约11.31°；去掉此已知槽内点后斜率0。验收应同时覆盖真实倾斜面、内点不足和变相机位姿，不能用绝对深度阈值替代通用几何判别。此为独立合成测试算例，非论文源码或真机实验。

源码运行时序图：**不适用**，截至2026-12-29 未确认作者公开实现，RPent 是基线而非 Obs2Act 代码。图为论文机制。

## 局限与风险

真机样本少，三轮后冻结，仅若干任务；成本不包含编写工具的开发支出。离线 QA 上的上下文压缩不可直接推出在线系统资源节省。感知工具低速运行，抓取滑移和动态力调节仍需低层反馈。

## 关联页面

- [机器人执行框架](../methods/robot-agent-harness.md)
- [工具调用接口](../methods/agent-tool-use-interface.md)
- [Agentic 操作](../methods/agentic-manipulation-policies.md)
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md) — 沿感知工具输出和下游动作两段定位操作失败。
- [Agentic Robotics 纵深路线](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [Obs2Act v1 论文原文归档](../../sources/papers/obs2act-arxiv-2612-40783.md)

## 推荐继续阅读

- [原文 §3.4、图4、表3与局限](https://arxiv.org/html/2612.40783v1)

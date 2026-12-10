---
type: "entity"
title: "ADLIB：人形移动操作中的按需动作改编 | ADLIB: Agentic Motion Adaptation on Demand for Humanoid Loco-Manipulation with Improvised Behaviors"
project_id: "adlib"
arxiv: "2612.05833"
venue: "arXiv:2612.05833v1"
project: "https://dnjsxor999.github.io/Agentic-Motion-Adaptation/"
tags: ["paper", "gatech", "loco-manipulation", "hri"]
status: complete
updated: 2026-12-10
related: ["../tasks/loco-manipulation.md", "../methods/robot-agent-harness.md", "../methods/agent-planning-feedback.md"]
original: ../../sources/papers/adlib_arxiv_2612_05833.md
sources: ["../../sources/papers/adlib_arxiv_2612_05833.md", "../../sources/sites/adlib-project.md"]
summary: "快速视觉决策模型在执行中编辑手部动作；没有可行编辑时才停下来请求语言智能体重选。"
---

# ADLIB：人形移动操作中的按需动作改编 | ADLIB: Agentic Motion Adaptation on Demand for Humanoid Loco-Manipulation with Improvised Behaviors

## 一句话定义

ADLIB 让慢语言智能体选动作，快决策模型随场景改变编辑运行中的动作，并仅在没有可信可行编辑时请求重规划。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| LA | Language Agent | 选动作模板、目标和提示 |
| DM | Decision Model | 视觉决策与运动调整 |
| IK | Inverse Kinematics | 检查手部轨迹可达及生成关节目标 |
| RGB-D | Red Green Blue and Depth | 彩色与深度输入 |

## 为什么重要

当目标只是挪了几厘米，重新让语言模型选动作可能太慢；但换手、走位或处理意外接触又不适合让执行器一直自行修正。工作重点是把二者分流。

## 核心机制

LA 从人工动作库选择模板、绑定目标并可附短提示。DM 根据最新彩色深度与几何关系为候选编辑打分，只有轨迹 IK 可跟随且不预测碰撞才接受。它把手部曲线重定位到目标并从当前阶段续接，不回到原起点；针对快速运动可预测接触时的目标位置。无可行候选、目标丢失、意外接触或无进展时停止并发事件给 LA。

## 项目流程图

```mermaid
flowchart TD
    A[任务与动作库] --> B[语言智能体选择动作和目标]
    B --> C[快模型选择可行编辑]
    D[RGB-D 与实时几何] --> C
    C --> E[IK 与控制器执行]
    E --> F{运动监视判定}
    F -->|变化可吸收| C
    F -->|不需编辑| E
    F -->|不可行或动作结束| B
```

## 实验与评测

| 设置 | 作者报告 |
| --- | --- |
| 15 项仿真任务 | 每任务 10 个种子；ADLIB 完成 121/150（80.7%），允许跨回合改善的最强对照 HuGo+ 为 36.7%。 |
| 总体消融 | 移除静默重编辑降为 39.3%；移除动作中重规划降为 58.7%。 |
| 受控目标变化 | 目标仍可达时 96% 正确响应，约 0.3 s 局部修正；超出可达时 88% 正确响应、0.5 s 内停下，但新动作约 7.5 s 后才跟上。 |
| Sprout 真机 | 展示抓摆动的香蕉、钻桌取玩具、放瓶到人手持的盘子等；不与 150 回合仿真成功率混合。 |

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践

分开记录视觉更新、编辑生效、停机和重规划事件的时间。分别测试目标可达范围内变化和越界变化；前者检验续接，后者检验停止与重选。预制动作、碰撞检查与执行限制仍是系统的一部分。

## 局限与风险

动作库是手工制作；论文的在线编辑主要适用于手部路径，行走、膝行与爬行仍依赖平台策略。语言重规划仍需秒级，几何可行不构成完整安全保证。官方项目页截至 2026-12-05 标注 GitHub 待发布，没有确认可运行源码、训练权重或全量回放数据下载。

## 对比

一次性生成执行程序的路线在覆盖到预期变化时很快，频繁咨询语言模型的路线更灵活但停顿长；ADLIB 的静默修正覆盖两者之间的部分实时变化。

## 结论

局部修正能否吸收环境变化，应决定是否调用慢速语言推理。

- 快速层要能停下来，不只是一直修正。
- 在动态任务中分别量化改变后的响应与整体成功率。
- 真机演示是可行性证据，不能外推到广泛任务或认证安全边界。

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 机构 | 佐治亚理工学院；Neuromeka |
| 作者 | Wontaek Kim、Daesol Cho、Jeongeun Park、Minjung Kim、Chan Lee、Jennifer G. Kim、Sehoon Ha |
| 原文 | [arXiv:2612.05833v1](https://arxiv.org/abs/2612.05833v1) |

## 关联页面

- [人形移动操作](../tasks/loco-manipulation.md)
- [机器人智能体执行框架](../methods/robot-agent-harness.md)
- [智能体规划与反馈](../methods/agent-planning-feedback.md)

## 参考来源

- [ADLIB: Agentic Motion Adaptation on Demand for Humanoid Loco-Manipulation with Improvised Behaviors 原文归档](../../sources/papers/adlib_arxiv_2612_05833.md)
- [adlib 项目页归档](../../sources/sites/adlib-project.md)

## 推荐继续阅读

- [15 项仿真及真机演示](https://dnjsxor999.github.io/Agentic-Motion-Adaptation/)
- [论文全文及附录](https://arxiv.org/html/2612.05833v1)

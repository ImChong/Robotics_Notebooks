---
type: entity
project_id: paper-sa-2605-13335-ego2world-compiling-egocentric-cooking-videos-in
tags: [paper, benchmark, egocentric-vision, embodied-planning, awesome-egocentric-vision]
status: complete
updated: 2026-12-12
arxiv: "2610.02715"
venue: "arXiv 2026"
summary: "Ego2World 将 HD-EPIC 烹饪标注编译成局部可观测的符号执行环境，以冻结任务条件分开量化目标达成、动作有效性与探索成本。"
related:
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ./awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/ego2world-arxiv-2610-02715-v1-audit.md
sources:
  - ../../sources/papers/ego2world-arxiv-2610-02715-v1-audit.md
  - ../../sources/papers/sun_awesome_ego_2605_13335_ego2world-compiling-egocentric-cooking-v.md
---

# Ego2World：将第一视角视频编译为可执行规划环境 | Compiling Egocentric Video into Executable Planning Environments

## 一句话定义

把真实人类烹饪视频的标注转成可执行的符号状态、操作规则与固定目标条件，让智能体仅凭局部反馈规划，而不是看完视频复述动作。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| GCR | Goal Completion Ratio | 每项任务按冻结条件计算部分完成 |
| TSR | Task Success Rate | 同时满足运行完成与全部条件 |
| VLM | Vision-Language Model | 视觉语言模型，用于局部视觉查询 |

## 为什么重要

动作名称与示范相似不代表动作有效；动作执行成功也不代表任务完成。例如，成功拿到玻璃杯却没有把指定饮料倒进去，不能算完成。这个区别对于 [机器人操作](../tasks/manipulation.md) 与 [视觉语言动作模型](../methods/vla.md) 评测同样重要。

## 核心机制

- **编译：** HD-EPIC 时序旁白和对象引用先分组，再映射到类型化的区域、对象、物质、产物及 155 种可执行动作。结构校验、局部语义复核与符号回放把每步输入、绑定、前置条件、效果和成功状态串起来。
- **执行：** 环境持有隐藏世界图；智能体只保留局部对象和区域信念。拒绝某一步不会回滚该步骤之前已经生效的操作。视觉查询返回历史区位图像与当前符号差异；信息冲突时差异优先，不会重新渲染图像。
- **评测：** 某些任务读取终态事实，另一些读取任务内已接受的事件。排队动作全部完成仍不等于成功；严格分数要求所有条件为真，GCR 按任务计算满足条件的比例，未完成的运行记零。
- **版本：** 原 [2605.13335v1](https://arxiv.org/abs/2605.13335v1) 在 v2 被作者撤回以避免两份稿件并存；使用当前 [2610.02715v1](https://arxiv.org/html/2610.02715v1) 的实验口径。新版正文/PDF 主标题短于 arXiv 元数据和项目页，但同为这个后续版本。

```mermaid
flowchart LR
  V["HD-EPIC 旁白与对象标注"] --> C["归一化、质量校验、规则回放"]
  C --> W["隐藏世界图与冻结任务条件"]
  W --> O["历史画面加当前局部状态差异"]
  O --> B["更新智能体自己的信念"]
  B --> P["规划并绑定具体对象"]
  P --> X["检查前置条件、执行并反馈"]
  X --> W
  X --> B
  W --> S["终态或已接受事件的任务评分"]
```

## 评测与指标

| 设置 | 作者报告的观察 |
| --- | --- |
| 同协议六种规划器，固定 105 项任务 | 34 项终态、71 项事件；Gemini 3.1 Pro 在整体 GCR 为 12.31%，完成运行 69/105；GPT-5.5 动作有效性 59.34%。这不是同一指标，且任务未完成也保留在分母。 |
| Qwen-Plus 配对保持/每组重置信念，51 项终态任务 | 保持时动作有效性 41.79% → 45.94%，视觉查询尝试 976 → 95，归因至动作组的 token 23.58M → 27.14M；两组严格成功同为 6/51。 |

## 工程实践

实验评测的是**符号烹饪环境**，不是接触动力学、视频世界建模、机器人真机执行或安全认证。视觉查询次数降低也不能直接兑换成费用或延迟降低。论文附录 F 将冻结记录的离线表格再生与从头运行策略分开：后者另需基准编译器、执行器、初始状态、任务合同以及合法原始数据和 API 访问。作者项目页的交互展示不是完整编译器；不据此绘制可运行实现源码时序，也未执行任何 API 或仿真。

## 常见误区与局限

覆盖的实际世界为符号厨房。控制器提供了局部观测、分组指令、动作提示和有限修复，因此模型差异不能独立归因于规划时长。配对记忆结论也不能扩展到未测模型。

## 与其他工作对比

HD-EPIC 提供真实静态记录；Ego2World 让新动作改变内部状态，额外需要整理绑定规则与任务合同。它的变化通过限定字段的符号差异表达，不以视觉渲染为标准。

## 结论

持续信念在既定设置减少了视觉查询并提高动作有效性，代价是更长上下文，严格任务完成没有检出提升。

## 推荐继续阅读

- [当前全文](https://arxiv.org/html/2610.02715v1) · [作者项目](https://sj-li.com/projects/ego2world/index.html)

## 关联页面与参考来源

- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：可对照认知与规划层的评测，分别记录符号环境中的目标完成、动作有效性与探索成本，不替代机器人策略的物理执行评测。

- [论文正文与项目页核对](../../sources/papers/ego2world-arxiv-2610-02715-v1-audit.md)
- [Awesome Egocentric Vision](./awesome-egocentric-vision.md) 历史清单第 073 项
- [机器人操作](../tasks/manipulation.md) · [VLA](../methods/vla.md)

---
type: entity
project_id: beyondcontact-function-aware-hoi
arxiv: "2612.08389"
project: https://daydreamer-f.github.io/BeyondContact/
code: https://github.com/Daydreamer-f/BeyondContact
tags: [paper, motion-retargeting, humanoid, pku, bigai, shanghaitech]
status: complete
updated: 2026-12-10
summary: "把接触的功能和优先级而不只是几何位置迁移到新本体与新物体。"
original: ../../sources/papers/beyondcontact_function_aware_hoi_arxiv_2612_08389.md
sources:
  - ../../sources/papers/beyondcontact_function_aware_hoi_arxiv_2612_08389.md
related:
  - ../overview/motion-retargeting-landscape-2026-h2.md
  - ../methods/robot-motion-retargeting-workflow.md
  - ../methods/trajectory-optimization.md
---

# 迁移接触功能的人物交互重定向｜BeyondContact: Function-Aware Retargeting of Human–Object Interactions to Humanoids and New Objects

## 一句话定义

把接触的功能和优先级而不只是几何位置迁移到新本体与新物体。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| HOI | Human–Object Interaction | 人体与物体交互 |
| CoM | Center of Mass | 质心与支撑条件相关 |
| VLM | Vision–Language Model | 识别接触用途和可用物体部件 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 北京大学、通用人工智能国家重点实验室（BIGAI）、上海科技大学 |

它补齐[动作重定向工作流](../methods/robot-motion-retargeting-workflow.md)中的一环，也说明[轨迹优化](../methods/trajectory-optimization.md)的约束和验收条件应与下游任务对齐。

## 核心原理与验证

1. 从示范提取持续接触，用语义标签定义接触的用途、用物理分析辅助判断重要性，在目标物上重新绑定可承担相同功能的表面区域。
2. 以接触优先联合优化全身姿态。若更高平台缺失上台段，可用 Kimodo 生成过渡，再放回同一求解器复核接触而不是直接接受生成结果。

## 评测结果

3. 六类接触宏平均：97% 保留、90% 功能达成；作者标注对照中最佳几何基线不超过 25% 保留。两项指标都不是机器人任务成功率。表 3 的 69% 是逐动作训练 mjlab 跟踪器后的仿真任务完成率。
4. G1 真机展示 4 段动作；A3/H2 是重定向示例。原方法保持参考时序与物体运动，遇到不能按原时序完成的动作仍有约束。

```mermaid
flowchart LR
    N0["人体与物体参考"]
    N1["接触用途和优先级"]
    N2["新物体部件绑定"]
    N3["全身优化与功能复核"]
    N4["缺失时补全再求解"]
    N0 --> N1 --> N2 --> N3 --> N4
```



## 对比

HOI-Retarget 用物体局部系中的接触点作目标；本文换物体时先判断能承担功能的区域再定锚点。OTRetarget 联合求机器人和物体位姿；本文的主要变化是迁移接触用途，并非任意重写物体动态。

## 结论

换物体后应优先验收**功能**，不是“足够靠近”。

- 将接触存在、承托或推拉功能、仿真跟踪与实机完成分开记录。
- 与[固定物体轨迹的 HOI-Retarget](./paper-hoi-retarget.md)和[联合求本体、物体轨迹的 OTRetarget](./paper-otretarget.md)分开选型。
- 作者代码仓目前没有可执行链，不能加源码时序图。
- [同名气流辅助操作研究](./paper-beyondcontact.md)是 arXiv:2611.03059，不是该论文的版本。

## 源码运行时序图

**不适用**：官方仓 `Daydreamer-f/BeyondContact` 截至本次核查声明代码清理发布中（being cleaned up for release），尚无可运行源码。

## 工程实践

在同物体和新物体两组条件各选测试，按用途登记接触失败；无法保住时先判断目标区域无解、时序不合还是局部优化失败。

## 局限

保持原参考时序和物体运动，部分接触须用 Kimodo 补齐或接受替代；G1 定性演示不能代替重复的真机评测。发布说明中的代码与数据待发布。

## 关联页面

- [动作重定向与轨迹验收](../methods/robot-motion-retargeting-workflow.md)
- [同类方法或基线](./paper-otretarget.md)

## 继续阅读

- [四类工具的选择与验收](../overview/motion-retargeting-landscape-2026-h2.md)

## 参考来源

- [一手资料归档](../../sources/papers/beyondcontact_function_aware_hoi_arxiv_2612_08389.md)
- [2026 下半年动作重定向选型](../overview/motion-retargeting-landscape-2026-h2.md)

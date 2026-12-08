---
type: entity
status: complete
updated: 2026-12-08
project_id: wbench-long
arxiv: "2612.05396"
project: https://meituan-longcat.github.io/WBench/long/
code: https://github.com/meituan-longcat/WBench/tree/main/wbench-long
code_scope: wbench-long
project_distinction: "长时导航基准是独立论文；同仓 wbench/ 对应另一篇 WBench 论文（arXiv:2605.25874）。"
summary: "WBench-Long 用逆动作回访与局部视觉测量评估交互视频世界模型的分钟至小时级控制、记忆、画质与效率。"
tags: [fudan, meituan, world-model, benchmark, navigation]
original:
  - ../../sources/papers/wbench-long-arxiv-2612-05396.md
sources:
  - ../../sources/papers/wbench-long-arxiv-2612-05396.md
  - ../../sources/sites/wbench-long.md
  - ../../sources/repos/wbench-long.md
related:
  - ../methods/generative-world-models.md
  - ../methods/ai-benchmark-evaluation.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
---

# WBench-Long：分钟到小时的交互世界模型评测（Benchmarking Interactive World Models from Minute to Hour）

## 一句话定义

从同一首帧和因果导航指令出发，对交互视频世界模型持续生成的画面同时测控制准确度、空间一致性、画质和运行代价。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| RRE | Relative Rotation Error | 相对旋转偏差，以角度度量。 |
| RTE | Relative Translation Error | 实测与指令位移的方向夹角，非米制轨迹误差。 |
| DA3 | Depth Anything 3 | 由局部窗口估计相对运动和深度。 |
| MEt3R | Metric for 3D Consistent Image Generation | 论文用以检验运动中相邻视图的几何一致性。 |

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 论文 | arXiv:2612.05396v1，2026-12-03 |
| 作者 | Kaining Ying、Hengrui Hu、Siyu Ren、Fengjiao Chen、Xuezhi Cao、Henghui Ding |
| 机构 | 复旦大学、美团 LongCat 团队 |
| 产物 | 840 个主会话、120 个场景、17 个开权重模型的对照；数据和评测实现可获取。 |

## 为什么重要

分钟级片段可能把时长上限、重启遗忘、方向衰减和远期回访失败藏起来。回访也不能只比两张图：如果模型原地不动，或早已生成近乎单色的画面，低图像距离并不是记住位置。

## 核心原理与方法

主集按 1、3、5、10、20、40、60 分钟分七档；另有短 L0 标定会话。每个会话给首帧、提示、时间表，按键和位姿模型由统一脚本驱动，不提供未来动作。对返回行程调度长度对等的逆动作，为不同模型配对同一计划回访。先在局部时间窗估相对运动，不强依赖全局累计轨迹；回访必须证明曾离开且画面有效，再判断是否接近早先画面。Revisit Excess 用相同门控下的非目标视图配对估计偶然匹配并扣除；Closed 额外约束实测返回。

```mermaid
flowchart LR
  A["首帧和因果导航脚本"] --> B["按键或位姿适配器逐块生成"]
  B --> C["视频、耗时与重启记录"]
  C --> D["局部相机运动估计与控制评分"]
  C --> E["计划回访对、离开与画面有效性门控"]
  E --> F["回访匹配与非目标视图对照"]
  C --> G["画质、几何和效率评分"]
  D --> H["按时长与模型汇总"]
  F --> H
  G --> H
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant Data as 公开首帧与会话数据
  participant Gen as generate.py
  participant Model as src/models 适配器
  participant Measure as tools/measure.py
  participant Main as main.py
  participant Eval as 回访对照与视觉评分脚本
  participant Score as tools/score.py
  Gen->>Data: load_cases 读取 L0 或 full
  Gen->>Model: reset 后按当前块的动作或位姿调用 step
  Model-->>Gen: 返回帧块并记录重启
  Gen-->>Measure: video.mp4 和 log.json
  Measure-->>Main: measure.npz 含局部相对位姿与回访量
  Main-->>Eval: full_results.json 与 L0 calibration.json
  Eval-->>Score: 非目标配对、视频质量与几何结果
  Main-->>Score: 控制与回访结果
  Score-->>Score: 生成 full_scores.json
```

## 工程实践

从官方仓库的 `wbench-long/` 执行，先确认适配器原生生成上限与重启行为，再用 L0 标定、168 会话 dev 调试、完整 840 会话作正式报告。DA3/DreamSim、d3-mini 与 MEt3R 对应不同运行环境；先对单个会话验证制品和时间轴，再分片。固定权重版本、设备和计时会话，单列原生连续生成时长。公开 MIT 实现和基准数据不替代第三方权重许可；本次为源码核对，未复跑 GPU 实验。

## 评测与对比

论文测试的 17 个模型中，9 个原生可持续生成一小时，6 个出现显著旋转误差上升。仍有 3 个模型的光流核查也支持转向衰减，避免把所有恶化都归为重建估计器问题。论文摘要中表现最强的模型短于等于 2 分钟的回访通过率为 82.52%，超过 10 分钟为 19.39%；这是按回访间隔做的结果，不是 1 小时会话的总体完成率。模型触及原生上限后可从最后存储帧重新开始，但此前隐藏状态没有保留。

## 局限与风险

本基准的误差来自生成和评估两条链，位姿估计及光流不能替代真实运动真值。门控回访排除了某些静止或崩溃输出，但仍依赖视觉匹配；通用视频模型在虚拟环境的成绩不构成真机导航、避障或安全验证。

## 结论

需要同时评估长时持续生成、动作响应和回访，不应只凭短片观感选择世界模型。

- 比对控制时固定指令和标定逻辑，分别汇报旋转、平移方向与停驻漂移。
- 比对记忆时报告回访间隔分桶、有效门控和非目标视图基线。
- 将原生连续运行与末帧重启分开，保留重启日志。
- 画质和视觉空间回访不等于真实导航成功率、可碰撞几何或闭环安全。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)：本基准测按动作生成视频时的可控性与记忆，而非训练方法。
- [AI 基准评测](../methods/ai-benchmark-evaluation.md)：同一动作脚本、校准和非目标回访对照可用于防止指标被伪解抬高。
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：对应第二层世界模型交互生成与长时空间记忆评测，画质与视觉回访不替代真机导航验证。

## 参考来源

- [论文 v1 归档](../../sources/papers/wbench-long-arxiv-2612-05396.md)
- [官方项目页核对](../../sources/sites/wbench-long.md)
- [官方仓库与复现入口](../../sources/repos/wbench-long.md)

## 推荐继续阅读

- [官方榜单与长会话示例](https://meituan-longcat.github.io/WBench/long/)，先看各时长分档；[数据卡](https://huggingface.co/datasets/meituan-longcat/WBench-Long)可用于检查会话输入。

## 参考来源

- [论文 v1 归档](../../sources/papers/wbench-long-arxiv-2612-05396.md)
- [官方项目页归档](../../sources/sites/wbench-long.md)
- [评测代码与数据归档](../../sources/repos/wbench-long.md)

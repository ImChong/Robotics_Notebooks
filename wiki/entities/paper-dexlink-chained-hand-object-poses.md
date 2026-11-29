---
type: entity
project_id: dexlink-chained-hand-object-poses
arxiv: "2611.34936"
project: https://dex-link.github.io/
code: https://github.com/meenalparakh/dexlink
tags: [paper, dexterous-manipulation, motion-retargeting, residual-rl, sim2real, princeton]
status: complete
updated: 2026-11-29
summary: "用稀疏的带时间物体路点与可重用静态手物姿态作为任务规格，重定向并串接参考，再用残差强化学习形成可执行的灵巧闭环策略。"
original:
  - ../../sources/papers/dexlink_arxiv_2611_34936.md
sources:
  - ../../sources/papers/dexlink_arxiv_2611_34936.md
  - ../../sources/sites/dexlink-project.md
  - ../../sources/repos/dexlink.md
related:
  - ../methods/toporetarget-interaction-preserving-dexterous-retargeting.md
  - ../methods/residual-policy-learning.md
  - ../tasks/bimanual-manipulation.md
  - ./paper-dexmachina.md
  - ../../roadmap/depth-imitation-learning.md
---

# DexLink：串接静态手物姿态的灵巧行为合成 / Synthesizing Dexterous Behaviors from Chained Hand-object Poses

## 一句话定义

指定物体在几个时刻应在哪里、手应该怎样与其互动，再把片段重定向为连续参考，用残差强化学习处理实际接触和动力学。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| BPS | Basis Point Set | 编码手关键点与物体近表面的位移、法向及物体坐标 |
| PPO | Proximal Policy Optimization | 学习围绕参考腕姿和指位的控制残差 |
| PD | Proportional–Derivative | 低层跟踪腕和指关节目标 |
| DTW | Dynamic Time Warping | 对齐并比较成功轨迹与参考的时序误差 |

## 核心信息

| 字段 | 内容 |
|---|---|
| 机构 | 普林斯顿大学（Princeton University）、NEC 美国研究院（NEC Laboratories America） |
| 版本 | [arXiv:2611.34936v1](https://arxiv.org/html/2611.34936v1)，2026-11-25 |
| 平台 | 仿真 Genesis + ROBOTERA XHand；真机 Franka + XHand 与 RGB-D 点云 |
| 发布 | 自有源码 MIT；发布任务 YAML、参考、42 套检查点与运行资产入口，第三方源数据独立获取 |

## 为什么重要

只给终点奖励，策略可能完成任务却用错抓型或路径；为每个新物体采集完整人类轨迹成本又高。DexLink 用可重组局部姿态锚点表达抓型、中间状态和节奏，同时保留物理策略调整空间。

## 核心原理

1. **指定意图。** 给定带时刻的物体位姿、关节状态及选定路点的静态手物模板。模板包含源物网格、源物系手关键点、源到目标的旋转；实验从 OakInk、ARCTIC 等取得。
2. **对齐和串接。** Drake/SNOPT 联合优化腕姿与指角，保留手形和手物几何（距离、方向、法向、归一化物坐标）。在物体坐标系插值腕姿，再插值手指与物体状态，做碰撞细化；参考不保证能完成接触任务。
3. **用残差闭环纠偏。** Genesis PPO 接收本体、接触、腕相对物体状态、参考和进度等信息，围绕当前参考输出有界腕/指残差，底层 PD 跟踪。沿参考随机重置，让并行环境同时覆盖长任务的多个阶段。

```mermaid
flowchart LR
  A["定时物体路点"] --> C["物体感知重定向"]
  B["静态手物模板、源目标对齐"] --> C
  C --> D["在物体系串接腕姿与指角"]
  D --> E["去穿透，生成粗略参考"]
  E --> F["沿参考分段重置，Genesis PPO"]
  F --> G["有界腕/指残差 + PD"]
  G --> H["可执行的闭环策略"]
```

## 源码运行时序图

按[固定版参考流水线](https://github.com/meenalparakh/dexlink/blob/2b54b109b69e75608797daf81828fdbaabf28582/dexlink/scripts/reference/run_task_pipeline.py)与公开训练入口整理，训练不是参考命令的内嵌步骤。

```mermaid
sequenceDiagram
  participant U as 使用者
  participant P as run_task_pipeline
  participant R as 重定向子进程
  participant B as build_sequence_from_spec
  participant C as Drake 碰撞细化
  participant T as dexlink-train
  U->>P: 提交任务 YAML
  P->>R: 运行显式或类别重定向
  P->>B: 构建序列并导出 RL 参考文件
  opt 启用碰撞细化
    P->>C: 读取参考并导出细化结果
  end
  P-->>U: 返回可读的参考 NPY 路径
  U->>T: 用该参考启动独立 PPO 训练
```

## 实验与评测

| 对照 | 作者报告 | 怎么读 |
|---|---|---|
| 尺度变化转移 | 20 个提举条件有 13 个完全成功；大尺度上的侧抓瓶和把手抓杯可降为 0 | 比较模板迁移，不是同一策略对任意几何的零样本承诺 |
| 四任务仿真消融 | 完整方法有序换抓 92.0 ± 12.2%、开本 100%、叠块 86.7 ± 16.2%、交接 97.3 ± 4.6% | 三种子；去互动奖励时仍可抬杯但指定换抓顺序成功为 0；DTW 只统计成功轨迹 |
| 参考密度 | 开本可用稀疏锚点；动态香蕉交接从密集参考获益 | 所需锚点密度随接触动态变化 |
| 四物体真机抓提 | 已见马克杯 7/10、芥末瓶 9/10；未见杯 6/10、积木 8/10 | 点云策略纯仿真训练；抓提并保持约 1 分钟，未真机验证双手交接或多步轨迹 |
| 30 个杯操作变体 | 共享策略均值 69.9%，放置组 0%；两个新尺度零样本 50% | 共享策略不等于各子任务均能完成；新尺度还另做微调 |

## 与其他工作对比

[DexMachina](./paper-dexmachina.md) 使用稠密手物参考，DexLink 试图以可复用局部模板和物体路点减少标注。论文的稠密跟踪对照使用不同训练预算、去模板奖励，并分别展示均值和最佳种子；迁移两段的 DexMachina 数值只对应原物体，不是同目标公平对照。[TopoRetarget](../methods/toporetarget-interaction-preserving-dexterous-retargeting.md) 同样追求保持手物关系，但采用的优化表示不同。

## 工程实践

固定版 CLI 实际列出 40 个实验任务和 3 个教程，公开文档列 42 套选择后的检查点，仅提举教程要先训练。复现需安装作者固定 Genesis fork、运行资产和权重并核对哈希。此处只读取代码和运行任务列表，未装全套资产或启动训练。原论文估计重定向约 10 分钟 CPU、学习 1–20 GPU 小时/任务，不能把任务描述耗时当作策略总成本。

## 局限与风险

依赖显式任务规格、可迁移模板、相关物体和零件对应关系。大尺度差异、快速接触、复杂放置和种子间方差仍明显；论文只测试刚体，真机范围只到少量抓提。资源档案与预制参考不代表可公开再分发的原始手物语料。

## 结论

可重组模板让同一抓取关系可迁移到不同物体，并能控制仿真策略的目标、抓型和节奏；残差接触控制仍不可省略。

- 对固定抓型分段设锚点，快速交接交叉检查锚点密度和策略稳定性。
- 分开记录任务完成率、动作是否按意图及种子间方差。
- 真机先按对象和姿态扩展低风险抓提评测，不能把四物体的结果外推到全部任务。

## 关联页面

- [TopoRetarget](../methods/toporetarget-interaction-preserving-dexterous-retargeting.md) · [残差策略学习](../methods/residual-policy-learning.md)
- [双手操作](../tasks/bimanual-manipulation.md) · [模仿学习纵深路线](../../roadmap/depth-imitation-learning.md)

## 参考来源

- [论文全文归档](../../sources/papers/dexlink_arxiv_2611_34936.md) · [项目视频归档](../../sources/sites/dexlink-project.md) · [源码与发布物](../../sources/repos/dexlink.md)

## 推荐继续阅读

- [官方项目的任务对照和真机抓提](https://dex-link.github.io/)

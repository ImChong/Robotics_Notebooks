---
type: entity
project_id: heuristic-learning-leaves-behind
title: "What Heuristic Learning Leaves Behind"
arxiv: "2612.48218"
code: https://github.com/koriyoshi2041/heuristic-learning-experiments
tags: [paper, heuristic-learning, code-as-policy, coding-agent, robot-control, meta-learning, hit, hitsz, warwick]
institutions: [hit, hitsz, warwick]
authors: ["Shuaizhi Cheng", "Huawei Zhang", "Jiayi Du", "Siyuan Li"]
status: complete
updated: 2027-01-02
summary: "研究启发式学习留给程序的并不只是固定动作，还包括可迁移的分组、观测与检验机制、更新规则。通过机器人仿真、缓存、规划和游戏中的反事实对照展示其适用与失效条件。"
original:
  - ../../sources/papers/heuristic_learning_leaves_behind_arxiv_2612_48218.md
sources:
  - ../../sources/papers/heuristic_learning_leaves_behind_arxiv_2612_48218.md
  - ../../sources/repos/heuristic-learning-experiments.md
related:
  - ./beating-neural-nets-with-code.md
  - ./ruhl.md
  - ./cbwbt-heuristic-whole-body-tracking.md
  - ../methods/coding-agent-verification-loops.md
  - ../methods/agentic-manipulation-policies.md
---

# What Heuristic Learning Leaves Behind｜启发式学习留下什么

[论文全文](https://arxiv.org/pdf/2612.48218v1) · [实验源码与数据](https://github.com/koriyoshi2041/heuristic-learning-experiments)

## 一句话定义

用受控干预研究编码智能体或人类调试后，程序究竟继承了什么：可直接执行的反射、跨任务共享证据的划分、主动感知与验证机制，以及用新反馈快速修订决策的规则。不是单纯文献综述，有原创对照实验。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| HL | Heuristic Learning | 运行、分析失败、改写程序的迭代过程 |
| LLM | Large Language Model | 开发期编码智能体的基座 |
| CI | Confidence Interval | 本论文统计区间，按独立桌/站点配对重采样 |
| ARC | Abstraction and Reasoning Corpus | 逐题开发程序、检验中间状态的实验 |

## 核心信息

| 项目 | 核对结果 |
|---|---|
| 作者 | Shuaizhi Cheng、Huawei Zhang、Jiayi Du、Siyuan Li |
| 机构 | 哈尔滨工业大学、华威大学、Stanford Online High School、哈尔滨工业大学（深圳） |
| 发表 | arXiv v1 2026-12-30，预印本 |
| 开放状态 | 代码、实验记录、复算脚本 MIT；外部组件各自许可 |
| 证据 | 机器人部分均为仿真；不是通用真机控制器或完整端到端训练基准 |

## 为什么重要

[Beating Neural Nets with Code](./beating-neural-nets-with-code.md) 强调开发期计算可沉淀为部署期便宜的程序。本论文追问下一层：即使旧动作规律已过时，它所区分的状态是否仍有价值？一个好规则可以让程序在执行时知道观察什么、何时调整、何时否定原先判断。对机器人控制而言，固定低层控制器和在线自适应并不矛盾。

## 核心机制

```mermaid
flowchart TD
    A["开发期固定任务与独立评分"] --> B["观察成功 失败与轨迹"]
    B --> C["人或编码智能体修订程序"]
    C --> D["沉淀固定动作与状态分组"]
    C --> E["沉淀观测 探测与更新规则"]
    D --> F["新环境执行"]
    E --> F
    F --> G["获取任务内反馈"]
    G --> H{"旧分组和动作仍适用"}
    H -->|"有证据支持"| I["复用或局部选择动作"]
    H -->|"不支持"| J["保守修订或扩大动作集合"]
    I --> K["固定验收器评估与交接"]
    J --> K
```

- **分组不同于答案。** FetchPush 将物理起点和目标转过 45°，旧动作选择在两组中平均变差；仍可用旧规则输出作为分组标签，分组计分好于混合计分。但本特殊几何简单反转旧答案更好，22.5° 时两组趋同，分组价值下降。
- **观测不同于奖励。** 两个失败的动作可能有不同误差来源。FetchSlide 两种动作的探测半径 10 cm / 8.5 cm，任务成功半径仍为 5 cm；同样两个 bit 可区分 58 张双未命中的桌。缓存实验保留边际成绩而改变组内共变，证明同一个观察可以导向不同决策。
- **主动感知与因果辨识。** 转笔 180 ms 的早期分类实际识别手指间摩擦而不是笔接触；将两种摩擦独立改变后暴露错误。560 ms 接触后的空手参照残差隔离笔贡献；分类器采用 32 隐藏 ReLU 单元，不是纯显式规则的万能证据。
- **适应的代价。** 设 H 个机会、k 个不计分探测、后续成功概率 p、固定成功率 q，期望净收益为 (H−k)p−Hq。若 p>q，回本要求 H>kp/(p−q)。这是固定成功率的简化分析，不代表所有任务。

## 源码运行时序图

针对实际开源的 FetchSlide 双 bit 决策，不是整个仿真系统：

```mermaid
sequenceDiagram
    participant P as data/O/deploy.py
    participant B as reference/main_book.json
    participant R as receiver
    participant I as instrument
    participant V as 冻结动作选择
    P->>B: pack_book 读取四张 80 格路由
    B-->>P: 16 个边界与四张策略表
    P->>R: 168 字节路由文件
    I->>R: 两个探测结果位
    R->>V: 依据 bit 选取路由表
    V->>V: 由 a 和 L 二分定位格子
    V-->>P: S 或 T
```

CLI 接受已产生的两 bit 和几何描述；不实际驱动机械臂。另一个 `data/O/verify.py` 读取三份 CSV、重建选择、按预算计分并对 64 桌分层配对 bootstrap。

## 评测与结果

| 实验 | 作者结果 | 边界 |
|---|---|---|
| FetchSlide 89 长斜向开发起点 | 27 → 30（放宽上限）→ 89（减轻首次推力） | 开发样本，非留出成功率 |
| Coding agent 两轮修改 | 只给结果 1.60%→52.92%；结果+轨迹 82.64%→95.07%；再给机制 72.99%→89.31% | 各 6 独立提交，10 新桌共 240 起点；计划对比校正 p=0.0625，非显著性结论；原桌可能退化 |
| FetchSlide 双 bit | 64 桌 ×96 机会：4,363 vs 4,113（+4.07pp，95% CI [2.83,5.34]）；固定 4,087，完整平面误差 4,439 | 已扣每桌两次探测；与固定策略比 16 机会 −3.22pp，96 机会 +4.49pp |
| FetchPush 交接 | 32 站平均目标内累计步数 +0.19，但末帧交接 −1.34pp；保守规则 +0.066 步 / −0.195pp；额外 40 ms 延迟时未过预设门限 | 更早达标不等于可交付 |
| 转笔接触 | 普通/高笔摩擦原动作 109/128 和 0/128；新固定 97 和 26；接触后分类选择 108 和 23 | 仿真 60 s 全程、至少 10 圈；两个动作均失败的覆盖缺口不能靠选择算法弥补 |
| 双臂转魔方探测 | 24 对观测前缀相同场景，接触分支全部完成；固定修正 0 对，观测不修正 1 对，中点 2 对 | 2.95 s 探测计入 46 s；连续偏移另用多次接触 |
| 车辆路径 | 96 新任务首轮 89 vs 76；重试后 90 vs 88 | 搜索预算固定，首轮提升不等于最终提升 |
| 推块扰动回归 | 93 普通起点所有修正子集输出相同；5 扰动组合中有修正 387/465，删除后 123/465 | 正常场景覆盖不足以判定冗余 |

## 工程实践

本次在固定代码版本独立运行官方双 bit 路由和离线复算，输出 S/T 与 6,144 条共同起点的重算均一致。未运行完整机器人仿真和智能体修改过程。

## 对比

固定代码策略将搜索计算前置，本文还考察部署时使用新观测的规则。与纯离线的 RUHL 不同，并未限定所有模块无神经网络。

## 结论

启发式学习不只缓存现成答案，更重要的是让程序在未来的任务中能够辨识、质疑并用较低代价修订答案。

- 训练与开发阶段保留失败轨迹，而不只收集二元成功标签。
- 区分动作规则、状态分组、观测工具、更新规则与评价器；能独立替换才能定位贡献。
- 不要从早期相关性推出物理因果，独立改变可能混淆的接触条件。
- 探测、修订与重试计入总任务预算；分别报告达标、保持、交接及退化。
- 保留扰动条件回归测试和失败证据；旧环境不触发的代码未必冗余。
- 对固定动作集合两方都失败的任务，需要更好的动作而不只是更聪明的路由。

## 局限与风险

开发者参与选特征、设计扰动及题目，作者成本未统一计入；多组结果复用评测面板，不能视为独立重复；代码改写实验仅每组六个提交。所有机器人结果均为仿真；ARC 为逐题开发，非盲测通用求解。不得把归档复算当作重新运行环境或真机验证。

## 关联页面

- [Beating Neural Nets with Code](./beating-neural-nets-with-code.md)
- [RUHL](./ruhl.md)
- [CBWBT](./cbwbt-heuristic-whole-body-tracking.md)
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)
- [智能体操作策略](../methods/agentic-manipulation-policies.md)
- [智能体机器人纵深路线](../../roadmap/depth-agentic-robotics.md)

## 推荐继续阅读

- [作者的完整实验索引](https://github.com/koriyoshi2041/heuristic-learning-experiments/blob/1eee18e784b768a96a762386da5f245502f4fa72/EXPERIMENTS.md)

## 参考来源

- [原论文与核对说明](../../sources/papers/heuristic_learning_leaves_behind_arxiv_2612_48218.md)
- [源码与离线复算归档](../../sources/repos/heuristic-learning-experiments.md)

---
type: entity
project_id: tower-benchmark
arxiv: "2612.47800"
project: https://tower-benchmark.com/
code: https://github.com/tower-benchmark/TOWER
tags: [paper, benchmark, bimanual, contact-rich, real2sim, manipulation, evaluation]
status: complete
updated: 2027-01-01
summary: "TOWER 是6类Jenga任务、两种高度的真机与仿真配对评测；用LHPR与ODR揭示终态成功率掩盖的过程进度和结构扰动。"
sources:
  - ../../sources/papers/tower-arxiv-2612-47800.md
  - ../../sources/sites/tower-project.md
  - ../../sources/repos/tower-benchmark.md
original:
  - ../../sources/papers/tower-arxiv-2612-47800.md
  - ../../sources/sites/tower-project.md
related:
  - ../tasks/manipulation.md
  - ../methods/sim2real-transfer-workflow.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ./robotwin.md
  - ./robodojo.md
---

# TOWER：接触耦合的双臂长程操作评测

[论文](https://arxiv.org/abs/2612.47800) · [项目](https://tower-benchmark.com/) · [代码](https://github.com/tower-benchmark/TOWER) · [文档](https://docs.tower-benchmark.com/) · [资产](https://huggingface.co/datasets/tower-benchmark/TOWER-Assets) · [模拟示范](https://huggingface.co/datasets/tower-benchmark/TOWER-SimData)

## 一句话定义

TOWER 把积木塔中改变支撑、接触和稳定性的动作串成可重复任务，用整任务成功、计划操作进度、非目标扰动三种互补视角，检验模型能否应对之前操作造成的结构变化。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| TSR | Task Success Rate | 整任务稳定完成率 |
| LHPR | Long-Horizon Progress Rate | 成功操作占所有计划操作比例 |
| ODR | Operation Disturbance Rate | 按约定计步的非目标扰动 |
| GSR / PSR | Grasp / Place Success Rate | 分组固定计划完成率 |
| MMRV | Mean Maximum Rank Violation | 跨域归一化排名违背 |
| CMA-ES | Covariance Matrix Adaptation Evolution Strategy | 自由运动系统辨识拟合 |

## 为什么重要

只看最终成功率会把接近完成和完全无法开始混为一谈；任务有依赖时，成功搬一个积木可能推坏另一个。TOWER 逐操作定义奖励与结构代价，不把短任务的零错误外推到长程任务。与普通 [操作任务](../tasks/manipulation.md) 和 [RoboTwin](./robotwin.md) 相比，突出物体支撑关系以及测量约束的 Real2Sim。

## 核心机制

```mermaid
flowchart TD
    A["两臂NERO和四路相机实物场景"] --> B["CAD 相机 关节响应 摩擦标定"]
    B --> C["匹配仿真场景"]
    A --> D["真实示范与独立训练"]
    C --> E["脚本示范与独立训练"]
    D --> F["真实域评测"]
    E --> G["仿真域评测"]
    F --> H["双人标注与仲裁"]
    G --> H
    H --> I["TSR LHPR ODR 与域内排名"]
```

- 6任务×2/3层，计划计数固定（例如F工具辅助抽取8→16）。每个计划操作最多记一次；LHPR分母含未开始/失败动作，非仅连续成功前缀。TSR仍需正确稳定终态，放置/插入要求10s。
- ODR计非目标块中心移动>10mm，同块同操作一次，跨操作重计，分母C+1−s（成功操作总数加失败回合1），不是尝试次数或百分比。
- 测量摩擦Jenga/Jenga静0.551、动0.263。CMA-ES先拟合armature/摩擦/延迟，再PD；每臂28拟合和28留出，位置RMSE降低28.0%/18.5%，但后臂两个关节恶化；延迟5/10ms是拟合而非实测通信RTT。
- 双NERO 7DoF，真机源18D（含两升降机构），SIM固定升降、实际16D联合位置命令；训练10Hz同步，早期仿真physics120Hz/step30Hz；执行16目标后重观测。论文与公开运行协议不同。

## 实验与评测

12000训练示范（真实6000遥操，仿真6000脚本）另48验证。4架构×12配置×2域×10=960人工评分回合，分别训练在本域评测，不是同一模型 sim-to-real。原始操作均值 Pearson .880、归一化LHPR .668（官网）、MAE .994个操作/16.8pp、MMRV .1217。五类任务升高后进度下降，平均79.62%→63.19%。31个零TSR设置仍有11.9–77.5% LHPR；例如Fast-WAM真实D三层3.1/4操作但0/10整任务成功。扰动排名前两OpenWAM/StarVLA交换而第三、第四不变；不是仿真成绩完全等于真机。

## 工程实践与代码验证

```mermaid
sequenceDiagram
    participant L as 人工标注CSV
    participant CLI as paper_metrics CLI
    participant M as metrics.validate
    participant A as metrics.aggregate
    L->>CLI: 带证据与模型标识的最终标签
    CLI->>M: 校验计划数 唯一标识和完整96组
    M->>A: 有效回合
    A-->>CLI: TSR LHPR ODR 和跨域统计
```

- 固定官方提交 c9f37864；运行 CPU 聚合参考 `python -m reproduction.paper_metrics verify`（10个文件校验通过），32项官方回归通过。此为标签统计公式和接口合同验证，非独立复现论文试验。
- 公开2026.11.1用Isaac Sim6.1、600固定场景50/配置、400Hz物理、自动评分、40–404s任务期限；论文5.1、420s与人工评分。不要直接混榜。
- 600精选模拟HDF5可获取，全部12k训练演示、真机源码、标注、模型权重未公开；公开资产卡GPU/posture验收字段为false。需独立GPU与策略服务环境，当前未跑GPU。

## 结论

长时程机器人评测应同时记录结果、计划完成度和对环境的副作用。归一化后跨域相关性低于原始操作数相关性，不能因任务长度共变就认为仿真验证能替代真实验收。TOWER 的固定结构和可检查评分适合建立分级验收基准。

## 与其他工作对比

TSR 对照采用终态稳定且完成全部操作的判定。长程任务出现同为零成功率的设置时，可用 LHPR 比较已完成的计划操作，再用 ODR 判断过程中对其他积木的扰动。例如 Fast-WAM 在真实三层 D 任务的整任务成功率为零，平均完成 4 个计划操作中的 3.1 个。

## 局限与风险

固定工位、两种高度、刚性积木；外推到真实开放场景及不同本体未验证。没有同权重零样本迁移证据，系统辨识参数只有自由运动拟合；高相关并非一致或因果证明。公开自动评分与论文人工标签不是同协议，不能声称完整复现。

## 关联页面

- [Manipulation](../tasks/manipulation.md)、[Sim2Real 工作流](../methods/sim2real-transfer-workflow.md)
- [评测选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)
- [RoboTwin](./robotwin.md)、[RoboDojo](./robodojo.md)
- [具身评测深度路线](../../roadmap/depth-embodied-eval.md)

## 推荐继续阅读

- [论文全文及附录](https://arxiv.org/html/2612.47800v1)
- [论文统计参考实现](https://github.com/tower-benchmark/TOWER/tree/c9f378641f3f64173ea4f2ba7dd00785149516ff/reproduction/paper_metrics)

## 参考来源

- [论文通读归档](../../sources/papers/tower-arxiv-2612-47800.md)
- [项目和数据卡](../../sources/sites/tower-project.md)
- [代码与测试](../../sources/repos/tower-benchmark.md)

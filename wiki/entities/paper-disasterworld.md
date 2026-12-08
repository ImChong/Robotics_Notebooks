---
type: entity
project_id: disasterworld
arxiv: "2612.06219"
project: https://disasterworld.github.io/
tags: [paper, benchmark, search-and-rescue, exploration, navigation, multi-robot, simulation]
institutions: [cmu]
status: complete
updated: 2026-12-08
summary: "DisasterWorld 用 24 个固定受损几何和 120 种任务配置评测多机器人限时搜寻幸存者，分别衡量发现早晚、最终发现比例和团队路径效率。"
original:
  - ../../sources/papers/disasterworld-arxiv-2612-06219.md
sources:
  - ../../sources/papers/disasterworld-arxiv-2612-06219.md
  - ../../sources/sites/disasterworld.md
related:
  - ../tasks/autonomous-exploration.md
  - ../tasks/zero-shot-object-navigation.md
  - ../comparisons/multi-robot-coordination-architectures.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
---

# DisasterWorld：灾后初期多机器人幸存者搜寻基准 | DisasterWorld: A Benchmark for Survivor Search in Immediate Post-Disaster Response

## 一句话定义

DisasterWorld 是一套多机器人灾后搜救仿真基准：机器人用机载传感器搜寻并上报多名幸存者，评估器用仿真真值衡量是否找对位置、何时发现以及付出多少路程。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| TIP | Time-Integrated Progress | 发现比例随时间曲线的归一化面积 |
| PPL | Progress-Weighted Path Length | 结合发现比例与路径效率 |
| RGB-D | Red, Green, Blue and Depth | 策略使用的彩色与深度观测 |
| USD | Universal Scene Description | 基准场景的封装格式 |

## 为什么重要

走遍区域、识别出人物、及时给出正确位置是不同的能力。基准要求闭环搜寻并提交定位报告，避免用静态图像识别分数代替任务效率。

## 核心原理

- **分开几何与任务变化。** 城市/郊区 × 飓风/龙卷风/火灾/地震 × 三档破坏程度得到 24 个受损几何，每个约 1 km × 1 km。每个几何采样五组幸存者配置，共 120 项任务；可换位置、姿态和遮挡而不必重建场景。同类不同破坏档位使用不同布局种子，不是同一地图上只改强度。
- **隔离策略与真值。** 策略从 RGB-D、自身状态和共享坐标系形成搜索目标并上报时间与估计位置；没有先验地图、精确人数或目标真值。真值由场景生成链同步导出，仅供评估器做匹配；同一幸存者只记最早一份有效报告。
- **按任务目标分指标。** TIP 同时奖励多找到和早找到；Progress 只看任务结束前找到的比例；PPL 再将 Progress 按参考最短路与机队实际总路程的比例折算。三者不能互相代替。

## 流程总览

```mermaid
flowchart LR
    A["带种子的城市或郊区布局"] --> B["灾害破坏规则与碎片物理沉降"]
    B --> C["固定几何与独立采样的幸存者配置"]
    C --> D["USD 场景与 Isaac Sim"]
    C --> G["独立真值 JSON"]
    D --> E["机载观测与多机器人搜寻"]
    E --> D
    E --> F["带时间和位置的报告"]
    F --> H["评估器：匹配并去重"]
    G --> H
    H --> I["TIP、Progress、PPL"]
```

## 源码运行时序图

不适用：截至 2026-12-07，[官方文档](https://disasterworld.github.io/docs/)明确标注基准运行代码和场景包未公开，文档指向的代码仓库公开访问返回 404。公开的接口与命令说明不足以核对可运行实现，不能把依赖 AirStack 的通用架构当作本项目的源码时序。

## 实验与评测

- 论文表 I 使用 120 项中的 **24 项**（每个几何选一组人员配置），合计 1,122 个仿真目标。每回合为 **8 台飞行机器人、600 秒仿真时间**，不是实机救援试验。
- 论文报告 RAVEN 的 **TIP 3.504%、终局 Progress 5.360%** 在五组对照中最高；Frontier 的 **PPL 0.001782** 最高（无量纲）。发现比例与路径效率的排序并不相同。
- 表 II 中，Frontier 的无遮挡/部分遮挡发现率为 10.32%/2.69%，RAVEN 为 5.56%/4.17%。这些子组与终局 Progress 使用不同汇总口径，不能直接相减。表 III 只有六个蹲姿目标，不据此推断一般蹲姿识别能力。

## 与其他工作对比

与找任意一个指定物类的[零样本目标导航](../tasks/zero-shot-object-navigation.md)不同，本任务只找人，但必须持续找多个实例、核对报告是否重复，并衡量在同一时限内找得有多早。它也不同于只比较地图覆盖率的[自主探索](../tasks/autonomous-exploration.md)。

## 结论

该基准检验的是整队能否在有限时间内用传感器发现并定位目标，不是单项检测器精度，也不是对实际救援能力的验收。

- 对照算法时固定几何、人员配置、机器人数量与时限。
- 同时报告 TIP、最终发现比例、团队路程和遮挡分组，避免某个单一分数掩盖漏检。
- 复现前先核对可获得的资产、报告匹配条件和参考路径口径，不把文档示例默认值当成论文设置。

## 工程实践

官方文档描述 Isaac Sim 场景、AirStack 飞行机器人集成和离线报告评估。文档示例是四机器人任务，并非论文表 I；文档也明确要求复现实验另核对匹配半径、参考路径等参数。当前可做协议核对，不声称已运行仿真或下载数据。

## 局限与风险

实验采用固定灾损几何和仿真机队，不涵盖继续坍塌等演变风险，不验证真实灾害、地面平台或真机通信。论文允许地面机器人接入，并不等于已在该平台上评测。论文的发布许可不能推定为场景包和第三方资产的许可证。

## 关联页面

- [自主探索](../tasks/autonomous-exploration.md) · [零样本目标导航](../tasks/zero-shot-object-navigation.md)
- [多机器人协同架构对比](../comparisons/multi-robot-coordination-architectures.md) · [导航纵深路线](../../roadmap/depth-navigation.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：将闭环多机器人搜救任务进度（TIP/Progress）与路径效率（PPL）对照第三层策略执行评测。

## 参考来源

- [arXiv v1 论文归档](../../sources/papers/disasterworld-arxiv-2612-06219.md)
- [官方项目与文档发布清单](../../sources/sites/disasterworld.md)

## 推荐继续阅读

- [官方评估文档：保存报告与评分边界](https://disasterworld.github.io/docs/evaluation/)

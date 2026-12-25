---
type: entity
tags:
- physical-ai
- awesome-physical-ai
- dataset
- paper
- awesome-world-action-models-rcl
- rcl-wam-catalog
status: complete
updated: 2026-12-25
original:
  - ../../sources/papers/bridgedata-v2-arxiv-2308-12952.md
arxiv: "2308.12952"
project: https://rail-berkeley.github.io/bridgedata/
code: https://github.com/rail-berkeley/bridge_data_v2
summary: "BridgeData V2（CoRL 2023）以低成本 WidowX 采集60,096轨迹、24环境、13技能，对比6种离线学习方法并验证技能多样性对未见任务的收益。"
related:
- ../methods/robot-learning-data-pipelines.md
- ../entities/paper-rcl-ref-aa9c28fbf4242ea03696-droid-a-large-scale-in-the-wild-robot-manipulati.md
- ../entities/awesome-physical-ai-natnew.md
- ../overview/awesome-physical-ai-technology-map.md
- ../methods/vla.md
- ../tasks/manipulation.md
- paper-rcl-wam-robot-learning-control-survey.md
- ../overview/rcl-awesome-wam-technology-map.md
- ../methods/generative-world-models.md
- ../tasks/locomotion.md
sources:
- ../../sources/papers/bridgedata-v2-arxiv-2308-12952.md
- ../../sources/repos/pai_awesome_dataset_085_bridgedata-v2.md
- ../../sources/repos/awesome-physical-ai-union-catalog.md
- ../../sources/repos/awesome-physical-ai-natnew.md
- ../../sources/repos/awesome-physical-ai-aichr.md
- ../../sources/papers/rcl_awesome_wam_ref_d0a7d699e0efc759ae64_bridgedata-v2-a-dataset-for-robot-learni.md
- ../../sources/papers/rcl_awesome_wam_catalog.md
- ../../sources/repos/awesome-world-action-models-rcl.md
project_id: 085-bridgedatav2
venue: CoRL 2023
---

# BridgeData V2

**BridgeData V2** 收录于 awesome-physical-ai（natnew、aichr）**第 085/384** 条，分组 **Datasets**。原策展实体沿用，已升级为基于 CoRL 原文的独立论文详解。

## 一句话定义

使用同构低成本 WidowX 250 机械臂、跨多场景采集人类操作与脚本轨迹，以离线策略训练验证数据规模和技能多样性对泛化的作用。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| OXE | Open X-Embodiment | 跨本体轨迹语料参照 |
| IL | Imitation Learning | 演示数据驱动的模仿学习 |

| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- 使用同构低成本 WidowX 250 机械臂、跨多场景采集人类操作与脚本轨迹，以离线策略训练验证数据规模和技能多样性对泛化的作用。
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 085/384 |
| 分组 | Datasets |
| 来源清单 | natnew、aichr |
| 主链接 | <https://rail-berkeley.github.io/bridgedata/> |
| 代码/仓库 | <https://github.com/rail-berkeley/bridge_data_v2> |

## 核心原理

1. 统一硬件：WidowX 250、Quest 2 VR遥操作，固定 RealSense D435 RGB-D、两个可重新布置的 RGB 相机及后期新增腕部相机。640×480 原始图像、5 Hz 控制；不是所有轨迹都有四视角与深度。
2. 场景内采全部可行任务，不要求物体/机器人每条都复位；约每50条更换对象、相机位置与环境相对布局，事后众包自然语言标签，避免观察直接泄露任务。
3. 50,365 条人工示教和9,731条随机脚本抓放轨迹（后者有失败），共60,096条、24环境、13种运动技能、100多对象。技能数按相似运动归类，不能与 DROID 的去重动词数直接比较。
4. 论文评估 GCBC、D-GCBC、ACT、CRL、LCBC、RT-1 六种算法，输入主要固定第三人称RGB（多数128×128；RT-1 320×256），目标图像或语言；动作是6D相对末端位姿增量加离散夹爪7D。训练时目标图像从同轨迹未来均匀采样。

```mermaid
flowchart LR
  HW["WidowX 250 与 VR"] --> C["多技能示教及脚本采集"]
  C --> A["事后语言标签和轨迹切分"]
  A --> D["TFRecord 或 RLDS 数据"]
  D --> P["目标图像或语言条件离线训练"]
  P --> E["已见、未见、跨机构真机评估"]
```

## 评测与指标

| CoRL 表2–4 平均成功率 | GCBC | D-GCBC | ACT | CRL | LCBC | RT-1 |
|---|---:|---:|---:|---:|---:|---:|
| 8项已见任务 | 49% | 49% | 41% | 42% | 23% | 49% |
| 6项未见组合 | 60% | 55% | 28% | 52% | 8% | 50% |
| 3项跨机构 Lab1→Lab2 | 30→13% | 23→13% | 3→10% | 13→20% | 13→3% | 47→40% |

每任务每方法10次 rollout；未见集包含不同对象、环境或二者均未见，不能把跨列差值说成所有分布都更容易。Fig.5 的相近规模3技能（28k）和13技能（27k）对照，未见抓放30%→65%（20次/策略）；只支持此消融设置。附录 Table6 两个任务 V1+PTR 5%、10% 对比 V2 65%、70%，V2 两行算术均值67.5%，表中0.70是作者汇总口径/舍入不明，保留两者。

## 结论

- 跨机构同构机器人零样本评测有成功轨迹，但绝不是跨本体迁移验证。
- 多技能、多场景规划采集，而非只提高重复任务量，得到更强未见任务结果。
- ACT 原论文50Hz、chunk100；这里重新适配5Hz、chunk5，约1秒目标窗口，体现控制周期与动作表示必须随数据调整。
- 数据为低精度或低力操作为主，不能证明狭公差装配、重物和高速动态控制。

## 工程实践

官方仓训练脚本以 JAX/Flax 实现多种策略，原始 JPEG/PNG/pkl 先转NumPy后转TFRecord，另提供256×256 RLDS。README列出 GCBC、LCBC、D-GCBC、GCIQL、CRL checkpoint，未提供 ACT 或 RT-1 的训练权重；同仓 JAX 依赖较旧，未经实际安装/训练。换本体须核对动作单位、坐标、夹爪及控制速率。训练可从少量样本验证字段、统计与时序；不得把数据许可从 MIT 代码许可自动推导。

## 源码运行时序图

```mermaid
sequenceDiagram
  participant T as experiments/train.py
  participant D as BridgeDataset
  participant R as tf.data TFRecordDataset
  participant A as JAX agent
  participant C as Checkpoint
  T->>D: 配置路径和 train val split
  D->>R: 读取序列化轨迹
  R-->>D: 解码动作与观测
  D->>D: 重标动作、归一化、分块及目标重标
  D-->>T: As numpy iterator 批次
  T->>A: create 与逐批 update
  A-->>T: 更新结果和验证指标
  T->>C: 定期保存
```

## 局限与风险

原论文的单机构采集、同一机械臂、低精度任务和各类视角覆盖不均衡限制泛化论断；脚本失败数据用于 BC 时应显式区分。正式评测并非直接复现所有数据发布后的组合。

## 关联页面

- [DROID](paper-rcl-ref-aa9c28fbf4242ea03696-droid-a-large-scale-in-the-wild-robot-manipulati.md)：固定本体但跨机构采集、真实空间多样性。
- [数据工程管线](../methods/robot-learning-data-pipelines.md)
- [具身数据纵深路线](../../roadmap/depth-embodied-data.md)

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

- [vla](../methods/vla.md)
- [awesome-world-action-models-rcl](paper-rcl-wam-robot-learning-control-survey.md)
- [locomotion](../tasks/locomotion.md)

## 参考来源

- [CoRL 正式论文、附录及核心源码核读归档](../../sources/papers/bridgedata-v2-arxiv-2308-12952.md)

- [`sources/repos/pai_awesome_dataset_085_bridgedata-v2.md`](../../sources/repos/pai_awesome_dataset_085_bridgedata-v2.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://rail-berkeley.github.io/bridgedata/>

- [`sources/papers/rcl_awesome_wam_ref_d0a7d699e0efc759ae64_bridgedata-v2-a-dataset-for-robot-learni.md`](../../sources/papers/rcl_awesome_wam_ref_d0a7d699e0efc759ae64_bridgedata-v2-a-dataset-for-robot-learni.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://proceedings.mlr.press/v229/walke23a.html>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://rail-berkeley.github.io/bridgedata/)

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://proceedings.mlr.press/v229/walke23a.html)

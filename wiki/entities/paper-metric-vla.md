---
type: entity
project_id: metric-vla
tags: [paper, vla, pose-estimation, robot-manipulation, tum, meta, siemens]
status: complete
updated: 2026-12-01
arxiv: "2611.37830"
project: https://colin-de.github.io/Metric-VLA/
summary: "Metric-VLA 以物体当前六自由度位姿、目标残差和视觉运动学跟踪构成控制闭环，在 LIBERO-Pose 与 ROP 上评估度量指令。"
sources:
  - ../../sources/papers/metric-vla-arxiv-2611-37830.md
  - ../../sources/sites/metric-vla.md
  - ../../sources/repos/colin-de-metric-vla.md
original:
  - ../../sources/papers/metric-vla-arxiv-2611-37830.md
---

# Metric-VLA：闭合三维物体位姿与动作之间的控制回路

*Metric-VLA: Closing the Loop Between 3D Object Pose and Action*

## 一句话定义

Metric-VLA 把自然语言转成固定的三维物体目标，以持续更新的当前位姿和目标残差调节 π0.5 动作专家，使执行结果进入下一轮规划。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 视觉语言动作策略 |
| RGB-D | Red, Green, Blue and Depth | 为物体跟踪提供度量深度 |
| IMM | Interacting Multiple Model | 在附着、静止和自由运动模型间融合 |
| ROP | Robot Object Pose in Real World | Franka 真机任务评测 |

## 为什么重要

“向右移动十厘米”既要记住物体初始位置，又要感知已经移动的距离。仅从当前图像推断下一步，未显式区分目标、本轮状态和剩余动作。该工作让度量任务的中间误差可观察，也可用最终物体位姿独立验收。

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 慕尼黑工业大学、慕尼黑机器学习中心（MCML）、SavorCode、Meta、西门子 |
| 论文 | arXiv:2611.37830v1，2026-11-27 |
| 平台 | 仿真 Panda；真机 Franka Research 3 |
| 任务 | 度量平移/旋转、语义空间关系、两者组合 |

## 核心原理与流程总览

- 初始 RGB-D 和指令送入目标推理器，分割目标物体并估计起始位姿。距离和偏航从指令数值解析；语义空间关系由学习到的位置及几何规则组合为 SE(3) 目标。指令视角与机器人基座坐标须明确变换。
- 当前位姿和相对目标误差各由一个 9 维向量编码（平移 3 维、旋转 6 维）。两路 token 进入动作专家，残差也调制流匹配时间嵌入。观察者坐标系中的当前位姿与基座系中的残差有不同角色。
- TAPNext++ 点跟踪配合 SAM 2/深度形成视觉相对位姿，机器人正运动学提供夹爪增量。IMM 结合夹爪开度在附着、静止、自由三个模式间切换；遮挡时利用运动学，视觉恢复时还能校正滑移。每块执行前 K 步后，更新位姿并重规划；不随执行中间观测重新定义目标。

```mermaid
flowchart LR
    A["指令与初始 RGB-D"] --> B["目标推理与几何组合"]
    B --> G["固定物体目标与起始位姿"]
    G --> C["当前位姿与目标残差 token"]
    V["视觉语言上下文"] --> D["π0.5 动作专家"]
    C --> D
    D --> E["执行动作块前 K 步"]
    E --> F["视觉点轨迹与夹爪运动学"]
    F --> T["IMM 更新物体位姿"]
    T --> C
```

## 源码运行时序图

**不适用**：项目页所链仓库目前只有 README 和演示素材，不含可执行实现、模型权重或基准包；上图依据论文方法，不代表已核验的源码调用链。

## 实验与评测

| 条件 | 作者报告 |
|---|---|
| LIBERO-Pose 540 项仿真任务，每任务一条 rollout | 全预测位姿设置 71.3%；七个学习基线最强 Cosmos Policy 17.4%，π0.5 为 4.4% |
| ROP，24 种日常物品、121 个 Franka Research 3 用例 | 88/121（72.7%），π0.5 为 29/121（24.0%）；平移/旋转中位误差为 1.52 cm/9.6°，对照 5.99 cm/79.1° |
| LIBERO-Pose 消融（表 2） | 真值位姿参考 80.7%；冻结两个初始位姿 token 为 26.7%，不可用来替代全预测成绩 |
| 跟踪消融（表 3） | 视觉与运动学融合的平移 RMSE 13.8 mm、旋转 RMSE 15.1°；纯视觉为 73.0 mm、26.0° |

## 与其他工作对比

与仅把深度加入策略输入相比，本工作显式更新对象状态和目标误差。与先定抓取再开环执行的模块化规划基线相比，它在每个动作块后重新观测；研究对照不等于所有 RGB-D 策略或规划器都会失败。

## 工程实践

复现时先确认观察者到基座的变换、RGB-D 标定、开度记录与动作时钟。论文仿真以 20 Hz 执行，预测 10 步、执行前 5 步；真机以 10 Hz 执行，预测 50 步、执行前 10 步。将最终位姿的任务容差、平移/旋转误差和滑移恢复分别记录，而不要只凭任务视频验收。

## 局限与风险

论文聚焦单阶段静态目标，不证明能处理动态目标或长程多阶段任务。真机很小的位移/旋转接近测量不确定性。项目页和仓库截至 2026-12-01 未公开可运行代码、权重或两个基准工件。

## 结论

度量操作的关键是让物体到目标的误差持续参与动作生成，而不是只增加视觉输入。

- 对数值指令先固定目标与参考坐标，不重复锚定初始位姿。
- 对遮挡和手内滑移分别检查运动学传播和视觉校正。
- 同报最终误差、成功判据及真值/预测输入差别。

## 关联页面

- [VLA 策略](../methods/vla.md)：动作专家与策略闭环。
- [机器人操作](../tasks/manipulation.md)：对象状态与任务验收。
- [LIBERO](./libero-benchmark.md)：LIBERO-Pose 的上游仿真基准。
- [π0.5](./paper-pi05-open-world-vla.md)：被扩展的策略底座。

## 参考来源

- [论文全文归档](../../sources/papers/metric-vla-arxiv-2611-37830.md)
- [官方项目归档](../../sources/sites/metric-vla.md)
- [官方仓库开放核查](../../sources/repos/colin-de-metric-vla.md)

## 推荐继续阅读

- [论文及配套项目](https://colin-de.github.io/Metric-VLA/)

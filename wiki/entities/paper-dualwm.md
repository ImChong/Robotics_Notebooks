---
type: entity
project_id: paper-dualwm
arxiv: "2612.29191"
project: https://jaibardhan.com/dualwm/
status: complete
updated: 2026-12-20
tags: [robotics, generative-world-models, manipulation]
summary: "同一动作条件扩散网络首步预测 DINOv2 特征供规划，随后可多步去噪输出视频。"
original: ../../sources/papers/paper-dualwm.md
sources:
  - ../../sources/papers/paper-dualwm.md
related:
  - ../methods/model-predictive-control.md
  - ../methods/generative-world-models.md
  - paper-rcl-ref-aa9c28fbf4242ea03696-droid-a-large-scale-in-the-wild-robot-manipulati.md
---

# DualWM：用单一扩散网络做特征规划与视频生成 / DualWM: Feature-Space Planning and Video Generation from a Single Diffusion Network

## 一句话定义

同一套动作条件视频扩散权重既能用一次网络调用预测一个未来块的 DINOv2 特征，也能继续多步去噪生成可视化视频。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| DINOv2 | Self-Distillation with No Labels v2 | 图像特征骨干 |
| DROID | Distributed Robot Interaction Dataset | 机器人操作数据集 |
| MPC | Model Predictive Control | 模型预测控制 |

## 为什么重要

把必须快速完成的候选排序与成本更高的视频重建区分开，便于给规划器分配算力。

## 方法与核心原理

- 在 Ctrl-World 视频骨干上加入 DINO 头，从 UNet 四个解码尺度读出特征。固定外部相机可按位置复制背景的最近特征；腕相机关闭复制门，不能假设相机运动时背景仍固定。
- 规划时以短历史、当前画面及候选路点和夹爪动作分别预测未来特征；用学习到的特征上下文续推多个动作块，无需生成中间帧。交叉熵法按末端预测特征与目标图像特征的逐格余弦代价重采样动作，闭环执行后再读新图像。
- 视频生成仍走完整扩散采样。预测特征只在中间噪声带回馈网络，过晚反馈会干扰细节。首步特征头和视频完成不是同样的计算量。

```mermaid
flowchart TD
  A["当前与历史图像 加候选动作"] --> B["动作条件扩散骨干首步"]
  B --> C["DINOv2 未来特征预测"]
  C --> D["仅在特征空间续推并与目标图比较"]
  D --> E["重采样动作 执行并重规划"]
  C --> F["中间噪声区间反馈预测特征"]
  F --> G["完成多步去噪并生成视频"]
```

## 评测对比与工程边界

- DROID 留出数据，单外部视角的规划运动误差相对最强特征空间基线 4.3→2.6 cm，三视角版本 1.5 cm。误差是留出轨迹指标，不能读作闭环物体操控成功率。
- 论文另测仿真及真机的目标图像闭环规划；报道的单步指**每个候选的每个未来块**，不是一次调用完成所有采样迭代，也不是整个动作块的执行时延。
- 规划以目标图像为参照，不宣称自然语言通用操控；视频外观改善也独立于物理正确性。排查规划时应分开看视角、特征代价与候选分布。

### 补充材料中的复现约束

- 附录 B：三路 192×320 图像分别编码后沿高度拼接；UNet 各帧输入有 777 通道：4 个带噪潜通道、4 个当前帧潜通道、768 个 DINO 通道以及 1 个置信度通道。候选动作是机器人底座坐标系下的绝对末端位姿（位置与欧拉角）加夹爪状态，共 7 维，按训练集百分位缩放。模型时间网格 5 Hz，每个预测块四个未来帧，对应 0.8 s。
- 附录 J / 表 S34：Franka Panda 五项任务使用人工设置的子目标，客户端将 5 Hz 规划轨迹插值到 15 Hz，执行后再观察并重规划。DualWM 两种视角配置合计完成 5/30，四个基线合计 1/60；三视角为 4/15，平均每次重规划 39.8 秒（含网络传输），并非实时。一个子目标失败即结束，因此不能把各规划器不同的已尝试子目标作为独立同分布样本直接比较。
- 附录 E、F、L：复制门主要改善外部视角静态特征和生成质量，不等价于提高规划精度；Bridge 的五块离线规划误差 33.3 cm，差于不动基线 21.6 cm，RT-1 的改善不能推广到所有本体。置信度用于训练和特征反馈，但论文没有把它当作规划代价值的权重。

## 结论

DualWM 将候选动作规划的特征输出和完整视频生成分开。

- 先比较相同搜索预算下的规划误差。
- 单独测一阶段特征推理与全视频生成耗时。
- 不能用 DROID 误差替代真机闭环结果。

## 工程实践

复验时应固定候选数、目标图和执行预算，再分别记录预测耗时、规划误差和成功率。

## 局限

真实机器人需要手设子目标；实验规划耗时不能视为实时控制频率。

## 关联

- [纵深路线](../../roadmap/depth-wam.md)

- [模型预测控制（MPC）](../methods/model-predictive-control.md)：对照基于预测模型反复评估候选、执行一段后重规划的闭环结构。
- [生成式世界模型](../methods/generative-world-models.md)
- [DROID 数据集](paper-rcl-ref-aa9c28fbf4242ea03696-droid-a-large-scale-in-the-wild-robot-manipulati.md)

## 参考来源与继续阅读

- [arXiv v1](https://arxiv.org/abs/2612.29191v1) · [作者主页](https://jaibardhan.com/dualwm/) · [来源核对](../../sources/papers/paper-dualwm.md)

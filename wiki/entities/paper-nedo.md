---
type: entity
project_id: nedo
project: https://zhoujingyu.com/nedo/
code: https://github.com/zhojyu/nedo
tags: [paper, nvidia, dalian-university-of-technology, simulation, cloth, deformable-objects]
status: complete
updated: 2026-12-07
summary: "NeDO 用图神经网络给隐式 Euler 能量求解器提出顶点更新，再逐迭代用 DAT 控制接触穿透；作者发布简化推理、预训练检查点及 WebGPU 演示。"
sources:
  - ../../sources/papers/nedo-author-preprint.md
  - ../../sources/repos/zhojyu-nedo.md
original:
  - ../../sources/papers/nedo-author-preprint.md
related:
  - ../methods/engineering-simulation-workflow.md
  - ../methods/robot-simulation-integration.md
---

# NeDO：神经可变形体优化器 / Neural Deformable Optimizer

## 一句话定义

NeDO 学的是**如何迭代降低能量**，不是从一帧直接猜下一帧。网络提出顶点位移，数值接触处理截断可能穿透的更新；每次修改实际状态后重新计算梯度。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| NeDO | Neural Deformable Optimizer | 从梯度短历史预测一次求解器更新 |
| GNN | Graph Neural Network | 在网格邻接关系上传播信息 |
| DAT | Divide and Truncate | 将试探位移截断到满足接触约束的范围 |
| VBD | Vertex Block Descent | 文中用于比较的顶点块下降求解器 |
| GIPC | GPU-based Incremental Potential Contact | 文中用于比较的 GPU 接触求解方案 |

## 核心信息

- 作者为 Jingyu Zhou、Chenyang Zhou、Junjie Cao、Miles Macklin、Anka He Chen；机构为大连理工大学、NVIDIA。
- 论文网络为 113,574 参数，训练用 15 件单层服装和 56 段人体动作。单张 RTX 4090 上作者报告 98 分钟；没有用教师求解器的轨迹作为监督，但仍要服装、动作和数值势能。
- 有公开简化推理、检查点、场景示例及项目页 WebGPU 演示。没有公开完整训练实现，本文也未重跑。

## 为什么重要

时序预测器如果每步只给一个结果，误差和穿透可能在后续累积。NeDO 将学习模块放进可迭代的数值求解循环，保留增加迭代预算、切换能量项、检查碰撞与停止条件的能力。对接触丰富的柔性物体，它更像学习到的优化步骤，而不是替代物理定义。

## 方法与核心原理

1. 隐式 Euler 时间步构造增量势能，从惯性预测初始化候选位置。网格连边用于消息传递，输入为当前梯度及过去梯度、位移的短历史。
2. 网络分别给出逐节点更新方向和全局步幅。真实碰撞检测与 DAT 截断仍由数值模块处理，不靠网络自己学会避碰。
3. 将接受的位移写回，将当前梯度及有效位移送入下一轮，达到迭代预算后更新位置与速度。训练以物理增量势能作目标，不蒸馏收敛解。

```mermaid
flowchart LR
    I["隐式 Euler 初始化"] --> G["计算当前位置的势能梯度"]
    G --> N["网格 GNN 给方向和步幅"]
    N --> T["碰撞检查与 DAT 截断"]
    T --> A["接受顶点更新"]
    A --> G
    A --> S["迭代结束后推进时间步"]
```

## 工程实践

- 建议分别验收残差、穿透三分类、关键约束误差和总帧耗时。比较迭代算法时固定网格、时间步、碰撞条件与迭代预算，别把同时间残差差距当成帧率加速。
- 简化版的典型入口是 `infer.py` 搭配 `two-layers.yaml` 和仓库检查点。机械臂示例为 Franka 和服装的仿真，不等于真实机械臂硬件验证；使用的第三方模型和网格须另查许可。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant CLI as infer.py
    participant Scene as 场景与控制轨迹
    participant Solver as NeDO 求解器
    participant Model as 势能与 GNN
    participant Contact as DAT 碰撞截断
    CLI->>Scene: 载入场景、材料和控制配置
    CLI->>Solver: 装载权重并推进仿真
    Solver->>Model: 求梯度并产生一次顶点位移
    Solver->>Contact: 截断不满足接触约束的位移
    Contact-->>Solver: 返回可接受的更新
    Solver-->>CLI: 步进完成，记录状态与指标
```

## 实验与评测

| 原文 | 结果 | 口径 |
|---|---|---|
| 表 1、附录表 4 | 两层服装 45.4K 三角面，1/300 s 时间步。5 次、20 次迭代分别为 64.98、28.40 有效 FPS | 单张 RTX 4090、按 60 Hz 渲染目标换算；两种设置的自接触、层间、服装与身体三类相交均为 0 |
| 表 1 | Breakdancing 的 5 次配置失败；20 次配置为 21.55 有效 FPS，三类相交为 0 | 简单案例所需迭代数不能外推到剧烈形变 |
| §4.4、收敛图 | 指定时间预算内，作者报告残差比 VBD 低约两个数量级、比 Newton 低约四个数量级 | 比的是残差，不是快 100 倍或 10,000 倍 |
| 附录 C | Two layers、每步 10 次迭代，碰撞检测约 53.5%，DAT 约 11.4% | 端到端瓶颈不只是网络前向 |

## 对比

一次性预测器不能在推理中继续优化同一时间步；NeDO 可调迭代数，并能与传统碰撞模块组合。与传统迭代法比较仍应区分同残差的耗时及达到同等视觉和接触质量的总开销。论文中 VBD 某些配置的自接触和层间相交为零，但服装与人体仍相交，不能只挑一列说“无穿透”。

## 局限

穿透结果依赖初始几何、碰撞检测与约束配置；当截断阻碍指定人体运动时，该时间步可能偏离原动画。训练时没有把截断放进循环。多层服装、体网格和机械臂示例说明作者所测仿真中的迁移，不等于任意材料已校准或获得实物误差保证。

## 结论

NeDO 把学习到的更新方向和可检查的接触处理分开。值得借鉴的是保留物理目标和迭代预算，再用学习减少达到目标残差所需的时间，而不是跳过数值验证。

## 关联页面

- [工程化仿真工作流](../methods/engineering-simulation-workflow.md)：分别验收几何、接触、误差和运行性能。
- [机器人仿真集成](../methods/robot-simulation-integration.md)：把柔性求解器性能和机械臂控制、资产导入及接触接口分开核对。

## 参考来源

- [作者论文与证据索引](../../sources/papers/nedo-author-preprint.md)
- [官方实现、检查点与发布范围](../../sources/repos/zhojyu-nedo.md)

## 推荐继续阅读

- [项目页与 WebGPU 演示](https://zhoujingyu.com/nedo/)：观察不同迭代预算下的交互折叠与体网格。
- [论文的收敛比较与附录性能表](https://zhoujingyu.com/nedo.pdf)：分别对照残差和有效帧率。

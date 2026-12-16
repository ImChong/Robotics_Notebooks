---
type: entity
project_id: trackback-humanoid
arxiv: "2612.16392"
project: https://bear-ty.github.io/Trackback_web/
code: https://github.com/bear-ty/Trackback
repository_owner: bear-ty
tags: [paper, humanoid, motion-retargeting, whole-body-control, differentiable-world-model]
status: complete
updated: 2026-12-16
original:
  - ../../sources/papers/trackback-arxiv-2612-16392.md
sources:
  - ../../sources/papers/trackback-arxiv-2612-16392.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../methods/robot-motion-retargeting-workflow.md
summary: "TrackBack 用冻结跟踪器与可微世界模型的执行反馈，在不改参考根轨迹的情况下修正 G1 关节参考。"
---

# TrackBack：用闭环执行反馈修正人形参考动作 | Improving Humanoid Motion Executability via Closed-Loop Execution Feedback

## 一句话定义

TrackBack 在人形动作参考和跟踪控制器之间加一层修正：保留骨盆根轨迹，只编辑关节参考，让下游跟踪器执行出来的动作更贴近示范。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| G-MPJPE | Global Mean Per-Joint Position Error | 世界坐标系中，实际执行相对对齐后示范的平均关节位置误差 |
| PA-Ref | Procrustes-Aligned Reference Error | 对齐后的参考姿态误差，不能替代执行指标 |
| TTO | Test-Time Optimization | 逐片段反复优化参考的对照方法 |

## 为什么重要

视觉估计的骨盆路径和关节姿态看着准确，执行时也可能因接触与反馈让骨盆跑偏。反过来，只要求容易跟踪，可能把步幅压小而偏离原动作。TrackBack 在同一根轨迹和初始姿态下比较小幅关节修正的执行结果。

## 核心机制

训练时冻结跟踪器与可微世界模型，以预测本体状态闭环滚动。将命令与预测执行都对齐到按机器人形态调整后的示范；将执行误差的梯度传回估计器的关节头和时序残差模块。初始根位置、根朝向及首帧关节角不被修正。部署时移除世界模型，一次前向生成修正后的标准关节与根轨迹文件，控制器仍负责闭环执行。

```mermaid
flowchart LR
    A["单目视频或已有 G1 参考"] --> B["原始关节与根轨迹"]
    B --> C["固定根轨迹，预测关节残差"]
    C --> D["冻结的跟踪器与可微世界模型闭环滚动"]
    D --> E["相对示范与原根指令的执行误差"]
    E -->|"仅训练时反传"| C
    C --> F["部署时导出关节和根轨迹"]
    F --> G["交由独立跟踪器执行"]
```

## 实验与评测

- 表 1：EMDB 视频输入的 MuJoCo 闭环评估中，Raw／Geometry-Only／TrackBack 的 G-MPJPE 为 345.12／344.40／316.85 mm；分别完成 496／492／500 个窗口（计划 541 个）。相较 Raw，参考姿态误差仅增 0.68 mm。执行更准不是因为改了骨盆指令。
- 表 2C：同一导出的参考直接交给未用于训练的 SONIC，配对 G-MPJPE 降 15.59 mm；TrackBack 完成 492/541 窗口。这里的零样本是跨控制器，仍是仿真，不是真机。
- 表 2A–B：RTX 3090 上的 2.17 ms 是一次修正 128 帧的时间，不包括视频估计、滚动跟踪或电机执行。TTO 可作为不训练修正器的替代，但论文所测设置每段需约 41.4 秒；其完成数为 504/541，不能说单次前向每项都优于 TTO。

## 与其他工作对比

BeyondRetarget 提供视频到机器人的初始参考。SuperMimic 可以提供跟踪器和执行动力学；TrackBack 把梯度用在上游参考修正，而不是改电机控制策略。它不向 SONIC 发送 latent，导出的是显式动作文件，需要使用对应动作加载器。

## 工程实践

官方发布的是 **Residual-Only**，不是论文联合微调的估计器关节头与世界模型全栈。发布接口在 50 Hz 输出网格上用 G1 SDK 关节顺序：`dof_pos[T,29]` 为弧度，`root_pos[T,3]` 为右手系 Z-up 世界坐标下的米，`root_rot[T,4]` 为 pelvis-local 到世界的 wxyz 单位四元数。非原生帧率先重采样；根数组与这一步之后的参考逐项相同。不得把模型限制关节编辑幅度误读为真机安全认证。

### 源码运行时序

按固定提交核查 `infer.py`、`trackback/io_utils.py`、`trackback/model.py`、`trackback/geometry.py` 与发布校验脚本，未执行推理。

```mermaid
sequenceDiagram
    participant C as infer.py
    participant IO as io_utils
    participant A as ResidualAdapter
    participant G as 约束检查
    C->>A: load_adapter 校验元数据并载入权重
    C->>IO: load_motion 读取 NPZ 并转为 50 Hz
    C->>A: 以关节、根位置与根姿态矩阵运行时序卷积
    A-->>C: 返回有界关节编辑，首帧编辑为零
    C->>G: apply_edit 并比较首帧、根和新增限位违例
    G-->>C: 通过后才允许导出
    C->>IO: save_motion 写入修正 NPZ
```

## 局限

固定根轨迹意味着修正器不能重规划错误的参考路径。论文指出，无里程计的 20–30 秒长回放中，未补偿的朝向误差仍会积累，局部收益减弱。公开代码及权重按 CC BY-NC 4.0 分发；闭环训练代码、联合权重、世界模型与评测集不在此次发布内。没有把示例文件的 50 Hz 当成实机闭环频率验证。

## 结论

TrackBack 最有价值的对照是：同一个根指令下，让同一个控制器因为关节参考更可执行而走得更准。导出的参考与实际执行必须分别评分。

## 关联页面

- [全身运动跟踪](../methods/whole-body-motion-tracking.md)：区分参考与执行。
- [动作重定向工作流](../methods/robot-motion-retargeting-workflow.md)：检查骨盆与关节的坐标约定。
- [BeyondRetarget](paper-beyondretarget-monocular-humanoid.md)：可用的估计前端。
- [SuperMimic](paper-supermimic.md)：跟踪与可微动力学。

## 参考来源

- [论文全文](https://arxiv.org/html/2612.16392v1) · [作者项目页](https://bear-ty.github.io/Trackback_web/) · [固定源码](https://github.com/bear-ty/Trackback/tree/771f12d6aee4ec594be2b5260ce013e493d96019)。
- [来源归档](../../sources/papers/trackback-arxiv-2612-16392.md)。

## 推荐继续阅读

先看图 2 和 §3.2，再看表 2B–C 与附录 G，把同一跟踪器的消融、跨跟踪器移植及无 RGB 的既有动作后处理分开。

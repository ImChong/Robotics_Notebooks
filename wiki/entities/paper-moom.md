---
type: entity
project_id: paper-moom
status: complete
updated: 2026-12-19
tags: [paper, humanoid, motion-retargeting, motion-generation]
arxiv: "2612.26521"
paper: https://arxiv.org/abs/2612.26521v1
project: https://bear-ty.github.io/MooM_web/
code: https://github.com/bear-ty/MooM
summary: "MooM 把视频和动捕恢复、文本和关键帧生成放在同一动作空间，再用各机型专属解码器输出关节参考。"
original: ../../sources/papers/moom_arxiv_2612_26521.md
sources:
  - ../../sources/papers/moom_arxiv_2612_26521.md
  - ../../sources/sites/moom.md
  - ../../sources/repos/bear-ty-moom.md
related:
  - ../methods/robot-motion-retargeting-workflow.md
  - ../methods/whole-body-motion-tracking.md
  - ./paper-xretarget.md
---

# MooM：面向异构人形机器人的统一多模态动作引擎 | A Unified Multimodal Motion Engine for Heterogeneous Humanoids

## 一句话定义

先恢复或采样一段共享动作，再用各机型的解码头各自生成关节角和根轨迹；不是先生成一段完整的人体动作再逐机求逆运动学。

## 英文缩写速查

- **SMPL**：参数化人体模型，可提供姿态与体型。
- **DDIM**：这里用于从扩散先验采样动作。
- **PA**：对齐后的位置误差，不等于世界坐标跟踪误差。

## 为什么重要

当同一段示范要复用到多款机器人，最贵的步骤不必做多次。共享的是动作推断，仍需按机型检查关节空间、接触和跟踪。

## 核心机制

```mermaid
flowchart LR
    V["单目视频与相机轨迹"] --> E["视觉适配器"]
    S["SMPL 姿态与形状"] --> F["动捕编码器"]
    F -. "单向对齐监督" .-> E
    E --> H["共享动作序列"]
    F --> H
    T["文本、稀疏姿态、已观测前缀"] --> P["分组掩码条件扩散"]
    P --> H
    H --> D["各机型关节解码头 + 根轨迹恢复"]
    D --> R["关节角与根位姿参考"]
    R --> W["独立的闭环跟踪控制器"]
```

第一阶段用 BEDLAM 和 Human3.6M 配对视频与 SMPL 数据，从多机型的运动学误差联合训练编码器与解码器。跨模态对齐项只更新视觉分支；SMPL 编码器仍接受运动学监督。第二阶段冻结这套接口，在 HumanML3D 上训练扩散先验。稀疏姿态只约束姿态、根高度和倾角，前缀还可提供平面速度与转向，让续接不只对齐一张姿态。

共享序列是 `[T,266]`，每帧 256 维姿态编码加 10 维根运动；按论文一基索引，257–258 为平面速度，259 为高度，260 为偏航增量，261–266 为倾角表征。它既不是 266 个电机角度，也不是机载传感器观测。

## 评测与证据

| 口径 | 作者报告 | 边界 |
| --- | --- | --- |
| G1 单目视频，MotionPRO | 342/362 段完成，跟踪后对齐误差 39.01 mm | 平地 MuJoCo；WHAM + NMR 同样完成 342 段，域内 BeyondRetarget 的误差更低 |
| G1 文本生成，HumanML3D | 仿真跟踪完成 117/128，GENMO + GMR 为 112/128 | 语义检索、对齐误差与执行完成是不同指标 |
| 新机型 Fourier N1 | 冻结原模型，用缓存 SMPL 编码训练约 0.61M 参数解码头；RTX 3090 上训练与验证共 630.56 s，另有 36.25 s 预计算 | 10.5 分钟不含预计算，也不是新机型全流程部署。N1 只做运动学评估，部分未修正姿态会出现自交 |

## 与其他工作对比

- **对比「先生成人体动作再逐机求逆运动学」管线**：MooM 在共享 `[T,266]` 动作空间统一承载视频/动捕恢复与文本/稀疏姿态/前缀条件生成，再由各机型专属解码头直接输出关节角与根轨迹，复用多模态动作推断成本。
- **对比 MotionPRO 与 HumanML3D 基线**：在 G1 单目视频（MotionPRO）平地 MuJoCo 评测中，MooM 与 WHAM + NMR 均完成 342/362 段，而域内 BeyondRetarget 的对齐误差更低；在 G1 文本生成（HumanML3D）上，MooM 仿真跟踪完成 117/128，高于 GENMO + GMR 的 112/128。
- **对比 [XRetarget](./paper-xretarget.md)**：XRetarget 侧重在直接迁移已有关节参考时显式保留连杆方向与足接触时序；MooM 侧重跨模态共享动作编码与多机型轻量解码头适配，下游仍需独立闭环跟踪控制器验证动态可执行性。

## 结论

**一句话总判：MooM 把多模态动作恢复/生成与异构机型解码解耦在共享动作空间，适合跨机型复用动作推断，但离线 30 Hz 参考轨迹导出不能替代闭环跟踪控制与真机验证。**

1. **按指标口径拆开阅读对比结果** — 跟踪完成率、对齐误差与语义检索分属不同维度，例如 MotionPRO 上与 WHAM + NMR 完成段数持平但域内 BeyondRetarget 误差更低。
2. **新机型适配须连同预计算与运动学检查一起核算** — Fourier N1 约 0.61M 参数解码头在 RTX 3090 上训练验证 630.56 s 另加 36.25 s 预计算，仅做运动学评估且存在未修正自交，不等同于新机型全流程部署。
3. **导出接口须显式核对关节与单位契约** — 30 Hz 参考以弧度、米与 wxyz 四元数导出，须按 `joint_names` 映射到目标机型（如 G1 `[T,29]`），再交由独立全身动作跟踪控制器检验支撑与动态可行性。
4. **部署与合规边界先行核查** — 非因果窗口扩散不可直接当作流式在线控制器，且仓库原创代码/文档与独立权重含非商业条款限制。

## 源码运行时序

```mermaid
sequenceDiagram
    participant C as infer.py
    participant I as moom.inputs.generate
    participant E as moom.engine.MooM
    participant A as moom.archive.write
    C->>I: 解析后传入一种主输入
    I->>E: 视频或动捕编码，或 compose 条件生成
    E-->>C: 共享动作序列
    C->>E: decode 目标机器人列表及可选前缀历史
    E-->>C: 各机型轨迹
    C->>A: 写共享与逐机 NPZ、motion.json
    C->>C: 可选构建离线 HTML 预览
```

## 工程实践

导出 **30 Hz** 参考不是 30 Hz 的在线推理或电机控制。输出关节角为弧度、根位移为米、四元数为 wxyz；G1 的 `dof` 是 `[T,29]`，按 `joint_names` 映射，而非假设仿真器或驱动器编号一致。先按[重定向工作流](../methods/robot-motion-retargeting-workflow.md)验收坐标、限位和支撑，再用[全身动作跟踪](../methods/whole-body-motion-tracking.md)单独评估动态可执行性。

## 局限

非因果窗口扩散不能直接当作流式控制策略；相机漂移可污染根高度。仓库公开了推理实现及权重获取说明，但未验证完整训练、N1 权重或真机部署。许可证含非商业限制。以上源码为静态核对，没有复现实验。

## 关联页面

- [动作重定向纵深：方法谱系](../../roadmap/depth-motion-retargeting.md#stage-3-方法谱系主线从-gmr-到物理感知重定向)
- [XRetarget](./paper-xretarget.md)：直接迁移已有关节参考时，显式保留连杆方向与足接触时序。

## 参考来源

- [论文原文及补充材料](../../sources/papers/moom_arxiv_2612_26521.md)
- [作者项目页](../../sources/sites/moom.md)
- [推理源码与使用条款](../../sources/repos/bear-ty-moom.md)

## 推荐继续阅读

先读论文 §3.2–3.3 理解训练与条件通道，再对照附录 E 的新机型实验与仓库机型表。

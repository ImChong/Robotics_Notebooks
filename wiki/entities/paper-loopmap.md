---
type: entity
project_id: loopmap
arxiv: "2612.10865"
project: https://facebookresearch.github.io/loopmap/
code: https://github.com/facebookresearch/loopmap
tags: [paper, computer-vision, 3d-reconstruction, sfm, transformer]
status: complete
updated: 2026-12-12
summary: "LoopMap 复用 VGGT-Ω 聚合器，每轮重注入图像证据，使多视图相机与几何预测可以按难度迭代修正。"
original:
  - ../../sources/papers/loopmap-arxiv-2612-10865.md
sources:
  - ../../sources/papers/loopmap-arxiv-2612-10865.md
  - ../../sources/sites/loopmap.md
  - ../../sources/repos/loopmap.md
related:
  - ./paper-vggt-visual-geometry-grounded-transformer.md
  - ./colmap.md
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-visual-perception.md
---

# LoopMap：循环前馈 Transformer 的运动恢复结构 | Structure-from-Motion by Looping a Feedforward Transformer

## 一句话定义

LoopMap 把一次性输出相机和三维几何的模型，改成保留原始图像证据、用同一组权重多轮修正隐状态的重建器。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SfM | Structure from Motion | 从重叠图像同时恢复相机位姿与场景结构 |
| AUC | Area Under the Curve | 论文统计相对位姿误差在角度阈值内的曲线面积 |
| ATE | Absolute Trajectory Error | 轨迹的绝对误差，依协议对齐和归一化 |
| BA | Bundle Adjustment | 显式联合优化相机与三维点的重投影误差 |
| RDD | Random-Depth Detached Post-Training | 随机展开轮数，仅末轮保留梯度的后训练 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | Meta Reality Labs、卡内基梅隆大学 |
| 最适合比较的场景 | 视图间重叠稀疏、只有间接重叠链、输入序列较长的离线重建 |

难例不一定缺参数，可能是相机信息需要跨更多视图传播。作者用受控合成视图图做诊断；这解释了为何增加有效深度有用，但不是关于所有 Transformer 的理论界。

## 核心原理

先用图像编码器生成固定输入，首轮直接执行多视图聚合器；随后把上轮的隐状态与固定的图像表征线性融合，再运行同一个聚合器。训练对每个样本随机选择轮数，前面各轮断开梯度，只在最后一轮解码并施加相机和几何损失。推理看连续两轮相机和图像 token 的变化；低于阈值或达到轮数上限时解码。达到阈值表示状态变化小，不等于误差已经达到所需精度。

```mermaid
flowchart LR
  I["多视图图像"] --> E["一次编码并保留图像证据"]
  E --> F["固定图像编码与上一轮隐状态融合"]
  F --> A["共享多视图聚合器"]
  A --> T{"状态变化低于阈值或达到上限"}
  T -->|继续| F
  T -->|停止| D["解码相机与稠密几何"]
```

## 实验与评测

| 条件 | 作者结果 | 读法 |
|---|---|---|
| TDX 2–128 视图，表 1 | 相对位姿 AUC@5°：自适应 78.3，固定一轮 69.0，全分辨率 COLMAP 58.2 | 不把单个角度阈值视为所有几何指标 |
| 长序列 1,025–2,048 帧，同表另一栏 | 自适应版 78.3、固定一轮 55.8、全分辨率 COLMAP 60.6 | 相同数字 78.3，但样本和帧数是不同统计口径 |
| CroCoDL GRANDE，表 23 | 1,600 帧，单张 A100 80 GB、启用主机卸载时，50.2 GiB 峰值显存、7.75 小时 | 不是实时 SLAM；显存不代表整机内存 |

## 工程实践

先用有充分重叠的短序列，核对相机内外参约定、角度单位、轨迹尺度与输出点云。在长序列实验中同时记录帧数、轮数、显存、主机内存和墙钟。项目页列出发布代码和权重，但权重仓为手动审批，且适用非商业研究许可；此处未下载或实跑。可用的离线 keyframe SLAM 示例不代表已验证实时机载导航。

### 源码运行时序图

对应固定提交 [`c9000a83`](https://github.com/facebookresearch/loopmap/tree/c9000a8307def5920f118fdb3dc70438f164d3f6) 的单机单卡 `loopmap-infer` 路径：

```mermaid
sequenceDiagram
  participant C as loopmap.cli.infer
  participant M as LoopMapper
  participant L as LoopMap.forward
  participant S as AdaptiveStopping
  C->>C: 获取图片或抽帧并统一尺寸
  C->>M: 从本地 checkpoint 加载并调用 loop
  M->>L: 传入图像与固定轮数或自适应配置
  L->>L: 初始化固定图像编码
  loop 最多到配置的轮数
    L->>L: refine_latent_once 更新隐状态
    L->>S: update 检查 token 变化
    S-->>L: 返回是否达到终点
    opt 终点或要求输出的轮次
      L->>L: 解码相机头与稠密头
    end
  end
  L-->>M: 返回所选端点
  M-->>C: 整理相机、深度和点图
  C->>C: 写 NPZ，可选导出 PLY
```

## 与其他工作对比

[VGGT](./paper-vggt-visual-geometry-grounded-transformer.md) 是前馈视觉几何模型。LoopMap 的研究直接从其后续的 VGGT-Ω 出发，在隐空间学习重复修正，而不是把 COLMAP 的 BA 当成内部模块。论文表 1 中，额外 BA 在最长序列档的 AUC@5° 为 79.5，自适应不加 BA 是 78.3；在 TDX 则是 75.1 对 78.3，不能说外接 BA 总有益或总无益。

## 结论

LoopMap 验证了几何模型可以复用权重、按视图难度增加推理，而不是每次强行固定深度。

- 对照固定一轮和自适应时，保留同一图像采样及评估协议。
- 统计推理轮数、耗时和显存，不把隐状态稳定误报为尺度已经确定。
- 需要在线应用时另测增量延迟、跟踪中断、尺度观测和恢复能力。

## 局限与风险

重建只确定到尺度，仍需外部尺度约束才适用于米制定位。成组图像处理使内存随帧数增长；自适应停止是经验启发式。公开包主要覆盖推理、基准和示例，没有核实完整后训练流水线可公开复现。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)
- [机器人视觉感知流程](../methods/robot-visual-perception.md)
- [COLMAP](./colmap.md)

## 参考来源

- [固定版本论文归档](../../sources/papers/loopmap-arxiv-2612-10865.md)
- [官方项目与示例](../../sources/sites/loopmap.md)
- [固定源码与权重发布范围](../../sources/repos/loopmap.md)

## 推荐继续阅读

- [项目页与长序列示例](https://facebookresearch.github.io/loopmap/)

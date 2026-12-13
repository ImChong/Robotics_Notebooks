---
type: entity
project_id: 4danything
arxiv: "2612.02443"
venue: "arXiv preprint, 2026"
project: https://4danything.github.io/
code: https://github.com/nathalie000/4DAnything
tags: [paper, 4d-reconstruction, gaussian-splatting, computer-vision, cmu]
status: complete
updated: 2026-12-13
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-visual-perception.md
  - ./paper-jojo4d.md
sources:
  - ../../sources/papers/4danything-arxiv-2612-02443.md
  - ../../sources/sites/4danything-project.md
  - ../../sources/repos/4danything.md
original:
  - ../../sources/papers/4danything-arxiv-2612-02443.md
summary: "4DAnything 从单目视频恢复一个目标的统一高斯表示、逐帧非刚性形变和相机空间位姿，把真实视频上的逐段优化移到离线训练数据生成。作者公开推理代码和自身权重入口。"
---

# 4DAnything: Generalizable Feed-Forward 4D Reconstruction In-The-Wild · 面向真实视频的前馈式 4D 重建

## 一句话定义

从随手拍摄的单目视频中，4DAnything 恢复同一个动态物体的三维形状与外观，并分别估计它怎么变形、怎么相对相机移动。输出是带逐帧对应关系的物体表示，不是整场景物理模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| 4DGS | 4D Gaussian Splatting | 用共享高斯及随时间变化的形变表示动态物体 |
| DiT | Diffusion Transformer | 在多帧潜表示之间交换信息的生成骨干 |
| DPO | Direct Preference Optimization | 用成对的高分、低分候选改进生成模型 |
| EPE | End-Point Error | 实景评测中，相对参考二维轨迹的投影误差 |

## 为什么重要

逐帧做 3D 重建时，即使每帧看起来合理，同一个点也可能在前后帧找不到对应。4DAnything 让一个共享物体解释整段视频，因此可以区分物体自身形变与相机空间放置。这对提取运动线索有用；没被拍到的一面依然是模型推断，不是测量。

## 核心原理

1. **把 SAM 3D 扩到视频。** 对目标掩码和点图条件下的多帧潜表示加入跨帧注意力，并共享起始噪声，降低逐帧独立采样导致的跳变。
2. **从多帧解码一个物体。** 规范分支从多帧聚合外形；形变分支估计逐帧控制节点位移，将形变传给高斯点。每帧另有相机空间变换，不把整体移动混进局部形变。
3. **把慢优化移到训练侧。** 用 Lift4D 离线生成真实视频的伪标注，筛选后和合成数据混合。表 2 的 97,806 条训练序列中，80,019 条来自真实视频。后训练对模型生成候选进行排序，用偏好约束缓解伪标注误差。

```mermaid
flowchart LR
    V["单目视频"] --> P["目标掩码与点图"]
    P --> T["跨帧生成潜表示与布局"]
    T --> C["共享规范高斯"]
    T --> D["逐帧形变"]
    T --> L["相机空间位姿"]
    C --> O["一致的动态物体"]
    D --> O
    L --> O
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant V as 输入视频
    participant P as precompute.py
    participant S as 片段目录
    participant R as infer.py
    participant G as visualize.py
    V->>P: 输入帧与可选目标提示
    P->>S: 写入帧、掩码、点图与相机参数
    S->>R: 读取预处理产物
    R->>S: 写入规范高斯、逐帧重建及轨迹
    S->>G: 读取预处理和重建产物
    G->>S: 导出相机视角与多视角视频
```

时序按[固定源码](https://github.com/nathalie000/4DAnything/tree/991f843e801118d13b226ad2b7a6b761d79027e9)核对。默认预处理用 VGGT-Omega 和 SAM 2.1；论文真实视频评测则用 Depth Anything 3，以及 DAVIS 自带掩码或 SAM 3，不应把两套流程视为同一评测配置。

## 工程实践

| 项目 | 核查结果 |
| --- | --- |
| 机构 | 卡内基梅隆大学（Carnegie Mellon University） |
| 发布范围 | 提供 MIT 推理代码和 [4DAnything 权重入口](https://huggingface.co/ncc2/4DAnything)；未核实完整训练数据或训练管线发布 |
| 复现门槛 | README 建议 32 帧至少 24 GB 显存，50 帧约 48 GB；SAM 3D Objects 与 VGGT-Omega 需另申请权重访问 |
| 输入范围 | 官方快速开始一次处理一个物体，可先检查掩码是否持续跟对目标 |
| 核查边界 | 未下载或运行模型，没有测得显存、耗时或硬件结果 |

## 论文结果与局限

- **合成评测：** 表 1 的 Syn4D 4D Chamfer distance 为 0.184；包括相机和物体运动，在首帧对齐后跨帧度量。Motion-80 并非每个指标都领先。
- **实景评测：** §4.3 的 39 段视频没有 4D 真值。表 1 的 EPE 0.056 以 CoTracker3 的二维轨迹为参考，不能等同于三维轨迹误差。
- **速度：** 表 1 的 8 帧序列耗时为 2.7 分钟，Lift4D 约 30 分钟，Motion 3-to-4 为 1.8 分钟。免逐段优化不等于实时，也不等于最快。

## 对比

逐帧 SAM 3D 缺少跨帧点对应；Lift4D 用逐段优化获得重建，也是本论文真实训练数据的生成工具。4DAnything 的改动在于把部分离线优化能力学进单次视频重建，而不是取消目标分割、点图或相机估计。

## 结论

这篇论文适合当作从视频提取有时间对应关系的物体表示的方法。

- 评估时把局部形变、相机空间运动和渲染外观分开。
- 先检查目标掩码，再看跟踪与遮挡后恢复。
- 若用来做机器人仿真，碰撞、尺度与接触参数还要另外验证。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)
- [机器人视觉感知](../methods/robot-visual-perception.md)
- [Jojo4D](./paper-jojo4d.md)

## 推荐继续阅读

- [论文正文 §3–4](https://arxiv.org/html/2612.02443v2)
- [作者交互演示](https://4danything.github.io/)

## 参考来源

- [论文原文归档](../../sources/papers/4danything-arxiv-2612-02443.md)
- [作者项目页归档](../../sources/sites/4danything-project.md)
- [源码与权重核对](../../sources/repos/4danything.md)

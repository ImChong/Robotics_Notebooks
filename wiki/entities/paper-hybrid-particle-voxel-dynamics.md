---
type: entity
project_id: hybrid-particle-voxel-dynamics
status: complete
updated: 2026-12-02
arxiv: "2611.04492"
project: https://jwang771.github.io/3dworldsimulator/
code: https://github.com/jwang771/3d-world-simulator
tags: [paper, world-model, perception, tactile, simulation]
summary: "3D World Simulator 在动作条件体素潜空间预测动力学，解码为共享几何、多视角图像和触觉，并提供四项任务的公开示范物料。"
original:
  - ../../sources/papers/hybrid_particle_voxel_dynamics_arxiv_2611_04492.md
sources:
  - ../../sources/papers/hybrid_particle_voxel_dynamics_arxiv_2611_04492.md
  - ../../sources/repos/hybrid_particle_voxel_dynamics.md
  - ../../sources/sites/hybrid-particle-voxel-dynamics.md
related:
  - ../concepts/world-action-models.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../overview/embodied-station-2026-11-04-57-papers-technology-map.md
  - ../queries/robot-perception-stack-selection-loop.md
  - ../overview/embodied-station-2026-11-05-43-papers-technology-map.md
---

# 3D World Simulator：粒子与体素混合动力学 | Hybrid Particle-Voxel Dynamics for Multimodal 3D World Simulation

## 一句话定义

把点云压缩进三维体素潜空间，用动作预测下一步潜变量，再解码出共享的三维几何、可从不同机位观察的画面和触觉。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RGB-D | Red, Green, Blue and Depth | 彩色与深度观测 |
| CD | Chamfer Distance | 两点集几何距离指标 |
| LPIPS | Learned Perceptual Image Patch Similarity | 图像感知差异 |
| MPPI | Model Predictive Path Integral | 论文未见物体规划实验使用的采样控制方法 |

## 为什么重要

若各个相机视角分别预测，遮挡、相对位置和长时运动容易互相矛盾。共享三维状态能让任意视角和空间对齐的触觉读取同一个预测世界，也能用于生成策略数据或检查策略表现。

## 核心机制

- 多视角 RGB-D 融合得到点云；稀疏体素编码器压缩占用空间。解码器由粗到细上采样体素再生成连续粒子，给视觉粒子赋高斯参数，另预测可选触觉粒子。
- 动力学把历史体素潜变量与机器人动作送进 3D 卷积和时空注意力，预测下一时刻潜变量。训练对历史混入预测值并逐步延长自回归长度，减少开环分布偏移。
- 解码能产生点云、跨视角一致的渲染和触觉预测；触觉仍是模型输出，不等于可替代标定后的触觉实测。

```mermaid
flowchart LR
    A["多视角点云与空间对齐触觉"] --> B["稀疏体素编码"]
    B --> C["三维潜变量历史"]
    D["机器人动作"] --> E["时空潜动力学"]
    C --> E
    E --> F["下一时刻体素潜变量"]
    F --> C
    F --> G["解码视觉粒子与可选触觉粒子"]
    G --> H["几何、多机位渲染与触觉预测"]
```

## 源码运行时序图

以下基于公开训练入口与 `demo.server_fast`、`demo.session` 的实现，不把网页录制播放算成本地推理。

```mermaid
sequenceDiagram
    participant U as 用户或浏览器
    participant H as Hugging Face 物料
    participant T as scripts 训练入口
    participant S as demo.server_fast 和 Session
    participant M as 潜动力学与解码器
    opt 复现训练
        U->>H: 取任务的处理后数据及切分
        U->>T: link_splits 然后 train_vae
        U->>T: export_latents 然后 train_dynamics
    end
    U->>H: 下载四项任务检查点和演示种子
    U->>S: 启动时指定 release 目录并选择任务
    loop 交互中有动作时
        U->>S: 键盘或操纵 gizmo
        S->>M: 由当前会话动作推进潜状态
        M-->>S: 返回预测状态供渲染
        S-->>U: 发布新帧
    end
```

## 实验与评测

- 表 1：六项 ALOHA 任务、200 步开环预测的聚合中，论文报告 PSNR 23.24、LPIPS 0.240、场景 CD 7.72、触觉 L1 0.081。不能把这些误差当成任务完成率。
- 图 6–7：在零件组装、折布和推 T 三项任务上，比较来自真实和生成数据的模仿策略，并对照仿真与真机表现。相关性来自特定任务、策略与初始条件，不等于仿真可以无条件替代真机。
- Deform360 上未见物体的几何结果较好，但部分图像指标劣于使用预拟合高斯模型的粒子基线。作者另示范未见物体与单臂设置的 MPPI。

## 与其他工作对比

与直接生成二维视频的 Cosmos 或 IWS 相比，本工作显式预测共享三维潜状态；与 PointWorld 或 ParticleFormer 相比，使用体素潜变量推进动力学并解码外观和触觉。这个差异不保证在所有指标和未见物体上都领先，论文附表的图像结果需要单独看。

## 工程实践

先选一项任务，下载 [Hub 公开物料](https://huggingface.co/datasets/jwang771/3d-world-simulator) 中对应数据、切分和检查点。检查点取 `checkpoints/` 下四项任务与公共资源，先用 README 的 `python -m demo.server_fast --release hub/checkpoints`；再试处理后数据到自编码器、潜变量导出、动力学训练的完整链。论文约 50 Hz 与 README 自报演示 35–50 FPS 是不同设置，均非本次实测。

## 局限与风险

截至 2026-12-02，[代码为 MIT](https://github.com/jwang771/3d-world-simulator)，[GitHub Releases](https://github.com/jwang771/3d-world-simulator/releases) 为空；[团队指向的 Hugging Face 快照](https://huggingface.co/datasets/jwang771/3d-world-simulator/tree/86c6dde19734f77f9f538538f195d4327144cfe0) 已列出折布、装箱、推 T、装配共 742 个处理后 episode，以及各自自编码器与动力学权重。未核实论文全部六任务、Deform360 预训练模型、下游策略权重或完整许可；不把四任务物料外推为全套复现。

## 结论

复现入口已经从「仓库可达」推进到四个任务确有数据与权重。先复跑其中一个，再逐项验证多视角、触觉、长程误差与真机效果。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md) · [世界动作模型](../concepts/world-action-models.md)
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md)

## 参考来源

- [原文 PDF](https://arxiv.org/pdf/2611.04492v1) · [项目与互动演示入口](https://jwang771.github.io/3dworldsimulator/)
- [原文归档](../../sources/papers/hybrid_particle_voxel_dynamics_arxiv_2611_04492.md) · [源码与物料核查](../../sources/repos/hybrid_particle_voxel_dynamics.md)

## 推荐继续阅读

- [生成式世界模型](../methods/generative-world-models.md)：对比图像空间和显式空间状态的预测接口。

---
type: entity
project_id: nvidia-gr00t-mimic-blueprint
tags: [repo, nvidia, synthetic-data, imitation-learning, sim2real, robotics]
status: complete
updated: 2026-12-25
project: https://developer.nvidia.com/blog/building-a-synthetic-motion-generation-pipeline-for-humanoid-robot-learning/
code: https://github.com/NVIDIA-Omniverse-blueprints/synthetic-manipulation-motion-generation
summary: "GR00T-Mimic 是 NVIDIA 的模拟轨迹生成和视觉增强蓝图；利用 Isaac Lab Mimic 将少量物体中心示范变换为大量成功轨迹，再通过 Cosmos Transfer-1 生成外观变体，区别于 DreamGen/Dreams 的新行为视频伪动作路径。"
related:
  - ./paper-hrl-stack-34-gr00t-n1.md
  - ./paper-gr00t-n1-6.md
  - ./paper-gr00t-dreams-synthetic-trajectories.md
  - ./mimicgen.md
  - ./paper-notebook-dexmimicgen-automated-data-generation-for-bimanu.md
  - ./isaac-gym-isaac-lab.md
  - ../methods/generative-data-augmentation.md
  - ../tasks/manipulation.md
original:
  - ../../sources/blogs/nvidia-gr00t-mimic-blueprint.md
  - ../../sources/repos/nvidia-gr00t-mimic-blueprint.md
sources:
  - ../../sources/blogs/nvidia-gr00t-mimic-blueprint.md
  - ../../sources/repos/nvidia-gr00t-mimic-blueprint.md
  - ../../sources/sites/gr00t-sim-dataset-card.md
---

# NVIDIA Isaac GR00T-Mimic Blueprint

## 一句话定义

从少数仿真遥操作演示生成大量新的物理可执行轨迹，再用受几何控制的生成模型丰富外观；目标是扩大已知技能的状态覆盖，而非直接从新指令生成未知动作。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| IK | Inverse Kinematics | 末端运动到关节解 |
| BC | Behavior Cloning | 模仿学习 |
| WFM | World Foundation Model | 用于增强视频的世界基础模型 |
| GMM | Gaussian Mixture Model | 混合高斯行为策略 |

## 为什么重要

纯遥操作采集时间长，物理模拟生成增加状态与物体初始位置覆盖，生成式视觉增强增加光照、材质、背景变化。与 [GR00T-Dreams](./paper-gr00t-dreams-synthetic-trajectories.md) 不同，模拟轨迹的动作标签来自仿真，不需要 IDM 从合成视频估计真实机器人动作。前提是视觉增强不能改变原动作所对应的物体、接触与时序语义。

## 核心原理

```mermaid
flowchart LR
  A["少量遥操作演示"] --> B["子任务及物体位姿标注"]
  B --> C["Isaac Lab Mimic 变换与回放"]
  C --> D["物理成功轨迹 HDF5"]
  C --> E["语义分割与表面法线帧"]
  E --> F["着色分割视频"]
  F --> G["Cosmos Transfer-1 视觉增强"]
  D --> H["保持动作标签并校验帧对齐"]
  G --> H
  H --> I["下游模仿学习"]
```

1. GR00T-Teleop：在模拟机器人上用 XR 或控制设备采示范；公开 notebook 从现成带标注的 HDF5 开始。
2. GR00T-Mimic：根据原子子任务的状态和目标物体新位置变换、插值、回放，保留成功轨迹。
3. GR00T-Gen：改变环境随机化参数，并可用 Cosmos Transfer-1 的边缘控制条件丰富合成图像。保持原运动语义不是生成模型自动保证的。
4. 下游提供模仿学习思路；蓝图 notebook 直接产物是轨迹 HDF5 与增强 MP4，并没有完成 VLA 数据合并或训练步骤。

## 工程实践

固定公开仓 `be780137` README 指 Ubuntu 22.04、Isaac Lab 2.0.2、Isaac Sim 4.5.0；模拟生成环境推荐 RTX A6000 48 GB，Cosmos 另节点 H100 80 GB 级，容器 `nvcr.io/nvidia/gr00t-smmg-bp:1.0`。示例任务 `Isaac-Stack-Cube-Franka-IK-Rel-Blueprint-Mimic-v0`，输入 `datasets/annotated_dataset.hdf5`，输出 `datasets/generated_dataset.hdf5`。帧目录按相机/环境/试次/步号索引；过滤短、间断帧，取末尾 120 帧，以 24 FPS 和法线着色的语义分割生成控制视频。必须重新校验增强视频与 HDF5 动作时序、相机及物体语义；不能直接把 24 FPS 视频当作电机控制时钟。

原仓演示使用特权 host-network 容器、无认证 notebook 与 Flask debug 服务，客户端关闭证书验证。仅在隔离可信环境使用，实际部署应收窄容器权限并启用认证/HTTPS。该仓 README 列各依赖许可证，未见独立根 LICENSE；不能笼统声明商用许可。

## 源码运行时序图

```mermaid
sequenceDiagram
  participant U as Notebook
  participant M as Isaac Lab Mimic
  participant F as notebook_utils
  participant C as cosmos_request
  participant A as app.py REST
  participant T as Cosmos Transfer
  U->>M: setup_async_generation and env_loop
  M-->>U: Successful HDF5 and rendered frames
  U->>F: get_env_trial_frames and encode_video
  F-->>U: Shaded segmentation MP4
  U->>C: process_video
  C->>A: POST /canny/submit
  A->>T: background transfer.py job
  loop Poll
    C->>A: GET /canny/status/job_id
    A-->>C: job state
  end
  T-->>A: enhanced MP4
  C->>A: GET /canny/result/job_id
  A-->>C: MP4
  C-->>U: save and display
```

已用合成空文件名、提取原源码纯 CPU `get_env_trial_frames` 验证连续试次被保留、间断和过短试次被排除；未执行 Isaac Sim、Warp GPU 着色、Cosmos API、模仿学习或真机。

## 评测与结论

官方 2025-03-18 技术博客报告 780k 模拟轨迹约等于 6500 人类演示小时、生成用时 11h，不能解释为完整模型训练、真人遥操作或 Cosmos 视频生成耗时。Franka 模拟堆方块例子用 1000 条成功演示训练双层 LSTM GMM BC，50 次仿真 trial 成功率 84%。博客称训练 2000 iterations、约 50 iterations/s 和约半小时，三者按字面不一致；没有给出计数定义或分阶段时间，保留官方口径，不据此估吞吐。博客宣传相对只用真机数据 GR00T N1 性能 +40%，未在该段列清完整对照设置；以 N1 论文具体表格为准。

## 局限与风险

依赖物体子任务分割、物理环境精度和源示范；柔性/接触丰富场景未必容易符号变换。视觉增强输出仍需核查空间/时间一致性；notebook 只演示 Franka，不能直接赋予任意人形机器人通用技能；报告未独立复现。

## 关联页面

- [MimicGen](./mimicgen.md)、[DexMimicGen](./paper-notebook-dexmimicgen-automated-data-generation-for-bimanu.md)
- [生成式增强](../methods/generative-data-augmentation.md)、[操作任务](../tasks/manipulation.md)
- [GR00T N1](./paper-hrl-stack-34-gr00t-n1.md)、[N1.6](./paper-gr00t-n1-6.md)、[Dreams](./paper-gr00t-dreams-synthetic-trajectories.md)

## 参考来源

- [官方技术博客归档](../../sources/blogs/nvidia-gr00t-mimic-blueprint.md)
- [公开仓固定版本及核查归档](../../sources/repos/nvidia-gr00t-mimic-blueprint.md)
- [公开模拟数据集](../../sources/sites/gr00t-sim-dataset-card.md)

## 推荐继续阅读

- [源码与 notebook](https://github.com/NVIDIA-Omniverse-blueprints/synthetic-manipulation-motion-generation/tree/be78013710543995b40a3a122294e6ab21699e67)
- [GR00T-Dreams 蓝图](./paper-gr00t-dreams-synthetic-trajectories.md) 对比视频生成和伪动作标签。

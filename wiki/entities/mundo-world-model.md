---
type: entity
project_id: mundo-world-model
arxiv: "2611.37932"
project: https://mundo-world-model.github.io/
code: https://github.com/Luo-Yihang/Mundo
tags: [world-models, 3d-reconstruction, real-to-sim, diffusion, robotics, ntu, sensetime]
status: complete
updated: 2026-12-08
related:
  - ./atlas-world-model.md
  - ./paper-world-t3.md
  - ../methods/generative-world-models.md
  - ../concepts/video-as-simulation.md
original:
  - ../../sources/papers/mundo_arxiv_2611_37932.md
  - ../../sources/sites/mundo-world-model.md
  - ../../sources/blogs/mundo_world_model.md
sources:
  - ../../sources/papers/mundo_arxiv_2611_37932.md
  - ../../sources/sites/mundo-world-model.md
  - ../../sources/blogs/mundo_world_model.md
  - ../../sources/repos/mundo.md
summary: "Mundo：从少量场景图片构建 3D 代理与可编程物理世界，利用 MuJoCo 状态、代理视频和参考图像驱动视频扩散渲染。"
---

# Mundo：定制世界模型（Mundo: Towards Customizable World Models）

## 一句话定义

Mundo 将少量真实场景照片或视频编译为可编辑的 **3D Proxy + Scene Program**，用物理仿真推进物体状态，再由相机条件化视频扩散模型把结果渲染成目标场景的观测视频；生成视频不是物理状态的真值。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLM | Vision-Language Model | 编辑与审阅代理场景的视觉语言智能体 |
| VAE | Variational Autoencoder | 将上下文视图和代理视频编码为视频 latent |
| DiT | Diffusion Transformer | 接受视频与相机条件的生成式 Transformer |
| RGB | Red, Green, Blue | 场景彩色视觉观测 |
| Real-to-Sim | Real to Simulation | 用现实场景资料重建可仿真环境 |
| 3D Proxy | Three-Dimensional Proxy | 用于场景几何、物体位置及仿真的显式代理 |
| FPS | Frames per Second | 视频生成吞吐帧率 |

## 为什么重要

纯视频世界模型可以生成像真实的画面，却不一定能显式查询物体姿态、接触事件或重放指定动作。Mundo 将**状态转移和视觉呈现解耦**：脚本 / MuJoCo 定义物体怎样动，代理视频传递时空约束，生成模型则依据原始照片恢复场景外观。这为特定场地的空间探索、机器人导航、操作演示和 Real-to-Sim 测试提供统一接口，但画面真实感不等于物理参数已验证。

**项目身份：** Yihang Luo 等 15 位作者的[预印本 v1](https://arxiv.org/abs/2611.37932v1)于 2026-11-27 提交。商汤公告将早期发布方表述为大晓机器人与南洋理工大学 S-Lab。11 月 30 日，作者发布推理实现和 LoRA。

## 流程总览

依据论文 §3 整理。相机用于栅格化代理；生成器以代理和上下文图像为条件。

```mermaid
flowchart TB
  IMG["场景照片 / 多视图视频"] --> GEO["恢复相机位姿与稠密几何"]
  GEO --> DET["3D 检测器初始化物体框"]
  DET --> EDIT["VLM 编辑代理 + 多视图数值拟合"]
  IMG --> EDIT
  EDIT --> REVIEW["独立审阅 Agent 检查全视图"]
  REVIEW -->|继续修正| EDIT
  REVIEW -->|通过或达到停止条件| WORLD["3D Proxy + 可编程 Scene Program"]
  ACT["动作脚本 / 质量 / 摩擦 / 外力"] --> WORLD
  WORLD --> SIM["MuJoCo 等仿真器推进世界状态"]
  TARGET["目标相机轨迹"] --> PROXY
  SIM --> PROXY["沿目标相机轨迹生成类别色 Proxy Video"]
  PROXY --> P_LAT["视频 VAE 编码代理帧"]
  IMG --> C_LAT["视频 VAE 编码上下文视图"]
  P_LAT --> GEN["视频扩散 Transformer"]
  C_LAT --> GEN
  GEN --> OUT["目标场景的生成视频"]
```

## 核心原理

### 1. 从影像到 3D Proxy

1. 3D 基础模型从多视角影像恢复相机位姿与稠密几何；3D 检测器（作者对比 Boxer、SpatialLM）初始化主要物体的包围盒。
2. 编辑 VLM 采用 *analysis-by-synthesis*：修改场景程序、从输入相机位姿重渲染、定位遗漏物体或错误边界，再在多个视角标记边缘并交给数值优化拟合**位置、尺寸、偏航角**。
3. 不参与拟合的视图用于验证结果，独立 reviewer agent 对所有输入视角复核；接受、几何改善停止或预算耗尽时结束。
4. 包围盒足以表达很多空间关系与简单刚体交互，但高精度接触可能需要更细网格、生成资产或库内现成的仿真模型。

### 2. Scene Program 管理可执行的世界状态

场景程序记录物体类别、位姿、尺度、质量、摩擦及更新规则。作者将运动表示为：

$$
S_{t+1}=f(S_t,a_t)
$$

其中 \(S_t\) 为可读写世界状态，\(a_t\) 是脚本/动作指令，\(f\) 可由 MuJoCo 等物理引擎或自定义程序执行。重力、碰撞、接触、机器人的操作轨迹在三维仿真中计算，**不是由 Plücker 射线或视频扩散模型求解**。项目页的 \(mundo.World\)、\(simulate\)、\(render\) 仅是经过简化的说明性代码，不应误当作可安装 SDK 的实测接口。

### 3. Proxy Video 与生成渲染

- 根据目标相机将仿真世界渲染成按物体类别平涂颜色的 **Proxy Frames**。它们提供运动、碰撞时间与位置、相机取景等几何 / 时间约束。
- 代理视频和上下文图像分别通过视频 VAE 取得 latent，按作者描述追加到目标视频的 latent 序列，供视频扩散模型使用。
- §3.4 还将上下文图像、采样的代理帧与文本提示交给多模态文本编码器。10 月博客曾描述 Plücker Camera Encoder；11 月论文的主模型和本次核对的发布版推理链未确认独立 Plücker 注入。表 5 把直接将相机嵌入注入 latent 描述为不使用代理视频的对照设定，不能将早期博客的接口直接移植到现版。
- 约 4 万对、来自 8 个来源的代理/目标视频仅用于渲染器训练；Agent 重建不使用这些训练样本。MiniMax H3 Ref2VA 在视频上训练 rank-128 LoRA，124 帧、640×480；长视频以 124 帧为块，保留 34 帧重叠，每块新增 90 帧，局部选取上下文图像。这不是跨长时段的物体记忆。

## 实验与对比

| 论文指标 | Mundo | 对照与评测口径 |
| --- | ---: | --- |
| 表 1：CA-1M / ADT，F1@25 | 51.3 / 39.3 | Boxer 41.0 / 35.5；10 个场景和 6 个序列，同用数据集相机位姿及深度；Mundo 三次运行均值 |
| 表 2：相机控制 PSNR | 15.91 / 15.41 dB | ScanNet++ / Tanks and Temples；后者 LPIPS 0.451 略逊于 FrameCrafter 的 0.450 |
| 表 3：物理交互轨迹 IoU／误差 | 0.83／12.7 px | 20 个场景，Wan2.2-Fun 0.78／19.3 px；参考为仿真轨迹，不是真实动力学测量 |

表 4 的 CA-1M F1@25 从 Boxer 的 41.0，经类别规划 43.6、组合 50.0 到迭代精修 51.3；RGB 自估几何版本为 49.8。表 5 有/无代理视频的 PSNR 为 15.14/11.64 dB（同初始化与预算的消融，不与表 2 混用）。机器人案例展示环境重建、导航和操作的合成观测，未报告真机策略提升。

## 工程实践

| 环节 | 可核对的接口 / 约束 | 工程含义 |
|------|--------------------|----------|
| 输入采集 | 官方新视角实验为 1–12 张图；大场景可用几十张 | 多视图覆盖不足的区域依然是生成推断 |
| 代理构建 | 包围盒、编辑/审阅智能体、跨视图优化 | 需要检查尺度、物体碰撞体、门/抽屉关节正确性 |
| 仿真执行 | 多数演示用 MuJoCo，Scene Program 设质量与摩擦 | 需校验接触参数，不把生成画面当真值 |
| 视频渲染 | Proxy Video + Context Views + 文本语义条件 | 相机坐标系、内外参和目标轨迹应一致 |
| 机器人应用 | 酒店楼层导航、洗衣房探索/开门、机械臂操作演示 | 展示了潜在训练/测试用途，未证明真机闭环策略收益 |
| 部署性能 | 论文附录 A.3：8×A100、32 步，124 帧约两分钟 | 不是实时机器人控制闭环的已验证吞吐 |

## 源码运行时序图

来源：[固定版源码](https://github.com/Luo-Yihang/Mundo/tree/cacb2cf80852c64b07b016e79b4f1d87abf7e057)。`render` 可跳过重建；`preview` 只输出代理视频，不运行生成模型；仿真动态代理可作为 `render --proxy` 的外部输入，不是每条路径都自动步进 MuJoCo。

```mermaid
sequenceDiagram
    participant A as mundo.cli
    participant B as reconstruct.pipeline
    participant C as 规划和代理工具
    participant D as render.pipeline
    participant E as 多卡 sampler
    opt explore 需要重建
        A->>B: reconstruct
        B->>C: 分类计划、Pi3X 或外部几何、SAM 3 与 Boxer
        C-->>B: 组合、拟合和复核后的场景
        B-->>A: world 目录与相机图像
    end
    A->>A: 载入 Scene 并规划相机路径
    A->>D: render 或传入已生成的代理视频
    D->>D: 校验分片数量，准备代理帧与分块上下文
    D->>E: torch.distributed.run
    E-->>D: 采样、解码并拼接 video.mp4
    D-->>A: proxy.mp4、video.mp4
```

[Hugging Face](https://huggingface.co/Luo-Yihang/Mundo/tree/cca93526cec394aac8270d16aaa6b15ed058acf5) 提供的是约 2.39 GB 的 LoRA，不是完整模型。还需 MiniMax-H3 底座和渲染依赖；重建另需 Pi3X、SAM 3、Boxer 及已认证的 Codex CLI 或 Claude Code。默认按 8 卡配置，权重切片数须与 GPU 列表一致。代码与 LoRA 标注 Apache-2.0，上游模型与资产各自授权。

## 局限与风险

- **几何与接触：** 代理包围盒对细粒度接触不足，小物体可能漂浮；视觉模型也会把抓取 / 交互细节生成错误。
- **长期一致性：** 作者明确没有长时记忆机制；物体长期动态变化及再次看到遮挡区域时可能不一致。
- **速度：** 论文报告的是多卡离线视频生成，不是机器人控制频率。
- **可信性：** 代理世界具有物理状态并不意味着重建质量、材质参数、生成视频及仿真到真机迁移已完成定量标定；官方未提供独立机器人策略成功率基准。
- **物理参数：** 质量、摩擦和恢复系数多为智能体设定的合理值，非直接由观测识别；软物体及流体不是此版验证范围。

## 关联页面

- [Atlas 世界模型](./atlas-world-model.md)
- [World-T3：相机条件世界模型](./paper-world-t3.md)
- [生成式世界模型](../methods/generative-world-models.md)
- [Video-as-Simulation](../concepts/video-as-simulation.md)

- [视频生成与编辑](../methods/video-generation-workflow.md)：对照生成条件与时间一致性。

## 参考来源

- [论文 v1 归档](../../sources/papers/mundo_arxiv_2611_37932.md) · [PDF](https://arxiv.org/pdf/2611.37932v1) · [HTML](https://arxiv.org/html/2611.37932v1)
- [Mundo 项目主页归档](../../sources/sites/mundo-world-model.md)
- [Mundo 作者官方技术博客全文归档](../../sources/blogs/mundo_world_model.md)
- [Mundo 官方 GitHub 状态归档](../../sources/repos/mundo.md)
- [Cameras as Rays: Pose Estimation via Ray Diffusion（ICLR 2024，Plücker 数学背景）](https://proceedings.iclr.cc/paper_files/paper/2024/hash/66175cc3d241c1702521dd836cd08585-Abstract-Conference.html)

## 推荐继续阅读

- [Mundo: From seeing a place to simulating what happens there（作者技术博客）](https://huggingface.co/blog/Luo-Yihang/mundo-world-model)
- [Mundo 官方交互演示](https://mundo-world-model.github.io/)

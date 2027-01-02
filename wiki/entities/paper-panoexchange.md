---
type: entity
project_id: panoexchange
arxiv: "2612.47118"
project: https://haowensun-me.github.io/panoexchange
code: https://github.com/sunboy0617/PanoExchange
tags: [paper, world-model, multi-agent, panorama, tsinghua, berkeley]
status: complete
updated: 2027-01-01
summary: "PanoExchange 以一个共享演化全景作为多智能体透视视频神经参考，通过初始几何引导的双向局部注意力改善共视一致性；公开推理代码与数据，训练权重待发布。"
sources:
  - ../../sources/papers/panoexchange-arxiv-2612-47118.md
  - ../../sources/sites/panoexchange-project.md
  - ../../sources/repos/panoexchange.md
original:
  - ../../sources/papers/panoexchange-arxiv-2612-47118.md
related:
  - ../methods/generative-world-models.md
  - ../methods/visual-3d-reconstruction.md
  - ./paper-gamma-world-multi-agent.md
  - ./paper-panoworld-real-world-panoramic-generation.md
---

# PanoExchange：共享全景状态的多智能体世界模型

[论文](https://arxiv.org/abs/2612.47118) · [项目](https://haowensun-me.github.io/panoexchange) · [代码](https://github.com/sunboy0617/PanoExchange) · [PanoXAgent](https://huggingface.co/datasets/Sunboy0617/PanoXAgent)

## 一句话定义

多视角首帧的深度投影构造共享全景，再让各智能体透视视频与同一全景视频经几何引导双向交换特征联合去噪，减少各自生成导致的共视不一致。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ERP | Equirectangular Projection | 全景等距柱状投影 |
| DA3 | Depth Anything 3 | 初始视图深度估计 |
| DiT | Diffusion Transformer | 视频生成去噪网络 |
| VAE | Variational Autoencoder | 共享视频潜变量编解码 |
| MAE | Mean Absolute Error | 共视重投影误差指标 |

## 为什么重要

每台智能体只看到局部区域，分别生成视频即使质量高也可能画出相互矛盾的道路和物体。共享全景提供显式神经上下文，但不是完整三维真值或受物理约束的环境状态。相机轨迹作为给定条件，非机器人动作控制生成。

| 项目 | 内容 |
|---|---|
| 机构 | 清华大学、加州大学伯克利分校、VinUniversity |
| 模型 | FLUX补全；Wan2.2-Fun Camera Control 5B透视共享分支 + TI2V-5B独立全景 |
| 数据 | PanoXAgent、CARLA/SimWorld 合成场景 |
| 开放状态 | 推理/数据预处理、公开数据；完整训练权重、训练代码待发布 |

## 核心原理

```mermaid
flowchart TD
    A["各智能体初始RGB与标定轨迹"] --> B["DA3预测深度与可靠点"]
    B --> C["共享全景相机 ERP 稀疏投影"]
    C --> D["FLUX 补全初始全景"]
    D --> E["初始全景六面与透视估深网格"]
    A --> F["共享的透视DiT"]
    D --> G["独立全景DiT"]
    E --> H["可见射线交点与局部token对应"]
    F <--> H
    G <--> H
    H --> I["双向残差注意力 联合去噪"]
    I --> J["共享VAE输出全景与多视角视频"]
```

第1阶段平均相机位置/方向，深度过滤低置信/天空点，ERP投影并补全。第2阶段共享透视模型与独立全景模型；初始场景网格由首帧+全景六面深度构造，每patch中心与四偏置射线保留最多两表面交点，投影后根据可见性检索3×3 token邻域，跨ERP接缝wrap，14层双向残差交换。两阶段8 H20、FLUX LoRA rank16/6000步，第二阶段rank64及全景损失权重0.25，训练第二阶段使用GT初始全景，部署由第一阶段生成。初始网格非实时物理更新，动态图像仍可能变形。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant D as demo.py
    participant P as pipelines.infer
    participant E as engines.Projection
    participant F as engines.Stage1
    participant G as engines.Encode Geometry
    participant S as engines.Stage2
    D->>P: case.json and runtime settings
    P->>P: load_case validates first frames and poses
    P->>E: DA3 depth projection
    E-->>F: sparse ERP and mask
    F-->>G: completed panorama
    G->>S: initial latents and geometry cache
    S-->>P: independent perspective and pano mp4
```

## 工程实践

[官方仓库固定版本](https://github.com/sunboy0617/PanoExchange/tree/f854addc8b4efab57fb55851a4f2dc65f32f0fdd) 的 `demo.py`→`panoexchange.pipelines.infer` 执行五阶段。实际输入要求显式的全景相机位姿与 panoworld_native_common 坐标，而非将任意OpenCV位姿改名；仅首帧、相机轨迹与描述，不读取未来GT RGB/深度。三个公开 2/3/4-agent 示例的 `--check-inputs` 均通过基础校验，77帧15fps，55个Python AST通过；不等同准确生成。完整权重未发布，README声明后续放出训练实现；不能直接复现论文训练。数据API显示公开不受gate，Apache-2.0仅数据许可，代码根目录没有明确LICENSE。

## 实验与评测

PanoXAgent 21,690训练样本，533双agent测试、三/四agent各50测试。每样本77帧15fps，CARLA和SimWorld，三个相机运动等级，GPT6设计场景，Qwen3.8 Flash给有效性打分和caption；相机动作从轨迹获得。

| 指标 | 对照 | PanoExchange |
|---|---:|---:|
| L3 PSNR（Gamma-World） | 16.87dB | 18.20dB |
| L3 LPIPS（Gamma-World） | 0.4398 | 0.3056 |
| 双agent共视PSNR（Solaris） | 15.54dB | 16.94dB |
| 双agent重投影MAE（Solaris） | 0.118 | 0.104 |
| 200样本消融PSNR | 无交换16.56 / 全局17.09 | 18.32 |

共视区域使用GT深度、相机姿态进行遮挡/深度校验，指标不能视作部署时无需标定或真实世界全域一致性。三/四agent在两agent训练后扩展成功是视频生成质量，不是多人多机任务协同成功。部分定性图用GT初始全景；残余蓝车变形与位置漂移，局部物理错误仍存在。

## 结论

共享全景+几何局部token交换改善多视角联合视频生成。
- 分开验证首帧补全、共视投影一致性与未见区域的真实程度。
- 模型当前无真实机器人动作执行或三维物理正确性保证。
- 代码和训练权重开放边界各自核实；3/3输入校验不是生成测试。
- 要用于多机规划，还须独立验证真实观察、动力学和闭环动作指标。

## 与其他工作对比

论文用 Gamma-World 对照 L3 相机运动下的透视视频质量，用 Solaris 对照双智能体共视区域的一致性。复用重投影误差时应沿用真值深度和相机位姿生成的有效区域掩码，并注明对应的运动等级和共视条件。

## 局限与风险

合成场景、固定短片窗口、初始几何对应、给定相机轨迹与描述；没有真实环境长期交互或闭环训练实证。遮挡变化与新出现物体可能破坏几何对应。缺作者训练权重，未独立运行生成。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)、[视觉三维重建](../methods/visual-3d-reconstruction.md)
- [Gamma-World](./paper-gamma-world-multi-agent.md)、[PanoWorld](./paper-panoworld-real-world-panoramic-generation.md)
- [多机器人协作纵深 Stage 3](../../roadmap/depth-multi-robot-collaboration.md)

## 推荐继续阅读

- [官方原文](https://arxiv.org/html/2612.47118v1)
- [官方代码](https://github.com/sunboy0617/PanoExchange)

## 参考来源

- [原文通读](../../sources/papers/panoexchange-arxiv-2612-47118.md)
- [项目归档](../../sources/sites/panoexchange-project.md)
- [代码归档](../../sources/repos/panoexchange.md)

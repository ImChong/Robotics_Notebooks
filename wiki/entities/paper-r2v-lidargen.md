---
type: entity
project_id: r2v-lidargen
arxiv: "2612.14275"
project: https://runyih.github.io/r2v_lidargen/
status: complete
updated: 2026-12-30
tags: [paper, tsinghua, driving, lidar, generative-ai, data]
summary: "以路侧多帧几何重建和目标位姿投影三视角条件，通过投影到真实相机的潜空间适配器与车载LiDAR生成先验合成目标点云；6.5–90米CD1.7035，代码和权重尚未公开。"
original: ../../sources/papers/r2v-lidargen-arxiv-2612-14275.md
sources:
  - ../../sources/papers/r2v-lidargen-arxiv-2612-14275.md
  - ../../sources/sites/r2v-lidargen-project.md
related:
  - ../methods/generative-data-augmentation.md
  - ../methods/robot-sensor-integration.md
  - ../methods/object-detection.md
  - ./paper-anyr2v.md
  - ./paper-geniedrive.md
---

# R2V-LiDARGen：路侧基础设施到车载 LiDAR 的跨本体生成

## 一句话定义

把路侧重建场景投影到目标车的虚拟相机，适配到真实车载相机潜空间，再利用车载 LiDAR 生成先验合成目标视点的点云。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| LiDAR | Light Detection and Ranging | 激光测距 |
| P2C | Projection-to-Camera | 投影条件到相机潜特征的适配 |
| FiLM | Feature-wise Linear Modulation | 按视点缩放和平移特征 |
| CD | Chamfer Distance | 点云距离 |
| JSD | Jensen–Shannon Divergence | 空间分布距离 |
| DiT | Diffusion Transformer | 扩散生成骨干 |

## 核心信息

- **论文：** [arXiv:2612.14275v2](https://arxiv.org/abs/2612.14275v2)，2026-12-10 修订，v1 12-09；提交 IEEE 的预印本，不代表已接收。
- **作者：** Runyi Huang、Yuheng Shi、Yichen Zhang、Miao Liu、Lei He、Keqiang Li。
- **机构：** 清华大学。
- **项目页：** [R2V-LiDARGen](https://runyih.github.io/r2v_lidargen/)；Code 按钮未链接实现，网站仓库不是训练/推理源码。

## 为什么重要

路侧感知不仅能扩展图像数据，还可向点云检测训练提供虚拟车载视点；核心难点在于稀疏投影和真实车载传感器的潜特征分布差距。必须分别验收几何距离、不同视点的遮挡和感知任务收益。

## 核心原理与流程总览

```mermaid
flowchart LR
    A["路侧相机与 LiDAR 序列"] --> B["动静分离与多帧几何融合"]
    P["目标位姿和车辆传感器外参"] --> C["三路虚拟视角投影"]
    B --> C
    C --> D["P2C adapter"]
    E["真实车载相机潜变量，仅训练监督"] -.-> D
    D --> F["车载 LiDAR DiT"]
    G["噪声 latent"] --> F
    F --> H["Range map 解码"]
    H --> I["目标车载点云"]
```

- 把跟踪物体变换到规范坐标聚合多帧，并将场景投影到 FW/RL/RR 三个车载相机条件，按深度排序渲染。
- 逐视图 FiLM GroupNorm 残差适配器用真实车载相机潜变量监督，MSE、余弦、统计矩与残差 L1 约束，输出层零初始化。真实车载相机仅训练监督。
- 从 Cosmos-Drive-Dreams 的 ImageToLiDAR 先验出发，微调 range-map tokenizer，先适应真实车载数据，再冻结适配器并微调 DiT。推理固定三组条件与一个从噪声去噪的 LiDAR latent，解码成 range map，再反投影点云；目标车实际相机和 LiDAR 不作为推理输入。

## 源码运行时序图

不适用：官方项目页仅展示论文及可视化，Code 为禁用链接，网站仓库仅含静态网页和媒体。未获得官方训练/推理源码，以上为论文算法流程而非源码调用链。

## 实验评测与对比

89个同步交通片段，60/15/14 clip 划分；选取有重叠的20帧片段，共82/14/20段（1640/280/400帧）。与 AnyR2V 的71/9/9与视频检测协议不同，不假定两个数据版本完全相同。训练4×A100 80GB；适配器学习率1e-4，最终微调1e-5。

| 6.5–90m 点云评估 | RS2AD-LiDAR | 适配 RangeLDM | R2V-LiDARGen |
|---|---:|---:|---:|
| CD ↓ | 1.7482 | 2.4456 | 1.7035 |
| JSD ↓ | 0.1430 | 0.0627 | 0.0546 |
| MMD ↓ | 3.14e-4 | 3.0947e-5 | 2.4034e-5 |

CD 相对降低2.56%/30.34%。七个视点中五个 CD 最优，FL（2.0671 vs 2.0004）与 FR（2.3795 vs 1.9591）反而较几何基线差。去密集重建 CD1.7935，去 P2C 2.5489，去车载先验2.4398；去P2C JSD0.0543略优于全模型0.0546，不能说所有指标一致变好。Range map PSNR11.4176、SSIM0.4004。

## 工程实践与局限

- PointPillars 使用真实数据训练后应用于生成的其他车辆点云，仅展示检测框；没有下游 AP、合成数据增广后的检测训练提升或真机闭环控制结果。
- 站点四车展示为选取窗口的定性演示，不能证明连续序列一致性；需要按原始场景切分、检验各视点有效覆盖和距离范围，不能把同一记录的生成副本当独立试验。
- 未公开可运行代码、模型和数据，网站仓库无许可证文件。无法独立 GPU 复现。生成点云距离改善不是车辆安全证明。

## 结论

相较 AnyR2V 的相机视频扩增，重点是车载 LiDAR 条件域适配与目标传感器生成；先核查几何真实性，再用留出真实检测评估验证数据价值。

## 关联页面

- [生成式数据增强](../methods/generative-data-augmentation.md)
- [机器人传感器集成](../methods/robot-sensor-integration.md)
- [目标检测](../methods/object-detection.md)
- [AnyR2V](./paper-anyr2v.md)
- [GenieDrive](./paper-geniedrive.md)
- [具身数据纵深](../../roadmap/depth-embodied-data.md)

## 参考来源

- [论文通读](../../sources/papers/r2v-lidargen-arxiv-2612-14275.md)
- [项目页核查](../../sources/sites/r2v-lidargen-project.md)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2612.14275v2)
- [Cosmos-Drive-Dreams](https://arxiv.org/abs/2506.09042)

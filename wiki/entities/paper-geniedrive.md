---
type: entity
project_id: geniedrive
arxiv: "2512.12751"
project: https://huster-yzy.github.io/geniedrive_project_page/
code: https://github.com/Huster-YZY/GenieDrive
weights: https://huggingface.co/ANIYA673/GenieDrive
status: complete
updated: 2026-12-29
tags: [paper, hku, huawei, hust, driving, world-models, occupancy, video-generation]
summary: "用连续 tri-plane 占用世界模型预测受控4D语义体素，再渲染多视角语义图指导视频扩散；三秒 mIoU42.59、占用41.38FPS，8帧视频 FVD55.93；训练与权重已发布但第一阶段完整标准训练未给出。"
original: ../../sources/papers/geniedrive-arxiv-2512-12751.md
sources:
  - ../../sources/papers/geniedrive-arxiv-2512-12751.md
  - ../../sources/sites/geniedrive-project.md
  - ../../sources/repos/geniedrive.md
related:
  - ./paper-anyr2v.md
  - ./paper-r2v-lidargen.md
  - ../methods/generative-world-models.md
  - ../methods/video-generation-workflow.md
  - ./paper-sa-2311-16038-occworld-learning-a-3d-occupancy-world-model-for.md
---

# GenieDrive：以 4D Occupancy 指导物理感知驾驶视频生成

## 一句话定义

给定历史三维语义占用和驾驶控制，先预测下一时刻场景结构，再投影成多视角语义图指导视频生成，而不是直接用动作到像素的黑箱预测。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VAE | Variational Autoencoder | 连续潜空间压缩与解码 |
| MCA | Mutual Control Attention | 占用与控制双向条件注意力 |
| MVA | Multi-View Attention | 同高度跨视角交互 |
| DiT | Diffusion Transformer | 视频生成骨干 |
| mIoU | mean Intersection over Union | 按语义类别平均交并比 |
| FVD | Fréchet Video Distance | 生成视频分布距离 |

## 为什么重要

道路区域、车辆及行人的三维占用提供比单帧视频更可编辑的条件，也让跨视角一致性有明确中间约束。该约束是由数据学习/渲染提供的物理先验，不是车辆受力或碰撞动力学的保证，更不是可直接发出控制指令的闭环驾驶策略。

| 项目 | 信息 |
|---|---|
| 机构 | 香港大学（University of Hong Kong）、华为诺亚方舟实验室（Huawei Noah's Ark Lab）、华中科技大学（Huazhong University of Science and Technology） |
| 作者 | Zhenya Yang、Zhe Liu、Yuxiang Lu、Liping Hou、Chenxuan Miao、Siyi Peng、Bailan Feng、Xiang Bai、Hengshuang Zhao |
| 发表 | CVPR 2026；arXiv v1 2025-12-14 UTC |
| 发布状态 | 2026-04-29 仓库发布公告；占用和视频训练/推理源码、检查点已列出，Stage1 占用完整标准训练无法复现 |

## 核心原理与流程总览

```mermaid
flowchart LR
    O["历史4帧语义占用"] --> V["连续 Tri-plane VAE"]
    C["驾驶动作条件"] --> M["MCA 与时空块"]
    V --> M
    M --> N["未来占用 latent"]
    N --> D["解码 4D occupancy"]
    E["外部或编辑占用"] --> R["六视角语义图 splatting"]
    D --> R
    R --> G["Wan2.1 与跨视角归一化注意力"]
    I["初始图像"] --> G
    G --> Y["多视角 RGB 视频"]
```

- 初始体素 200×200×16 经 3D卷积变成50×50×4×64，并以三轴 transformer 的 token 投影至 XY、YZ、XZ 三平面。拼接 50×58×64 相较 50×50×128，元素量为58%，三平面广播相乘和位置编码用于解码。
- MCA 双向交换占用与控制信息，以中间变换监督和历史特征时空融合预测未来。先独立压缩、冻结 VAE 训练占用预测，再联合优化；联合微调提升预报但损失重建精度。
- 占用经 splatting 输入预训练 Wan2.1-1.3B 视频模型。每组同一时刻和高度的跨相机横向 token 做注意力；新分支输出重映射至原特征均值/std，再残差注入，避免新模块破坏既有视频先验。
- 预测链和视频训练分开，外部真值或编辑后的占用也可直接运行渲染/视频阶段。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant C as occ_gen configs
    participant O as EE_World
    participant T as TriplaneVAE
    participant R as occ_rasterizer
    participant V as driving_video_generation.py
    participant W as WanFunControlPipeline
    C->>O: test.sh uses genie_occ.pth
    O->>T: encode history and decode rollout
    T-->>O: occupancy logits
    O-->>R: semantic occupancy predictions
    R->>R: project via camera calibration
    R-->>V: semantic maps and prepared reference frames
    V->>W: load model config and checkpoint
    loop diffusion steps
        W->>W: multi-view conditioned denoising
    end
    W-->>V: RGB frames for video export
```

实际入口分属独立环境，语义图和参考帧需通过 data_processing 准备，不是统一实时系统。源码读到跨视角每组固定6相机、h16/w32 latent patch，默认 scale0.2；详见[代码归档](../../sources/repos/geniedrive.md)。

## 实验评测与对比

nuScenes 700训练、150验证场景；Occ3D 2 Hz，4历史帧→6未来帧；视频内容12Hz，作者总训练8×48GB GPU。

| 指标 | 对照 | GenieDrive |
|---|---:|---:|
| 1–3s 平均占用 mIoU（I²-World） | 39.73% | 42.59%（+2.86pp，相对+7.2%） |
| 占用 IoU | 49.80% | 51.80% |
| 占用 FPS | 37.04 | 41.38 |
| 占用参数 | 22.71M | 3.47M |
| 8帧 FVD（UniScene） | 70.52 | 55.93（−20.7%） |

去 MCA、去 E2E 的平均预报 mIoU 为38.96、39.79；联合优化第16 epoch 预报42.59但重建70.07（初始86.15），预训练重建不能和最终预报指标视作同 checkpoint。4–6 秒平均27.33，6秒23.66，远期仍不准确。

视频 S/M/L 分别8/37/81帧，L 以滚动到241帧（约20s）。FVD 分别55.93/98.06/92.78/137.25；同241帧 MagicDrive-V2 FVD94.84更低，条件与分辨率不同。作者报告视频生成平均4.36秒/帧、11.72GB VRAM，因此占用41FPS不是渲染吞吐，12Hz不是生成速度。所有指标均为论文实验，非本次独立复现。

## 工程实践

根 MIT，HF 公开权重非gated；可选 4组预渲染示例（每组6视角条件与参考图）跳过完整数据集。占用训练 VAE 与 Stage2 可读，Stage1 提供初始化 checkpoint 而非精确标准训练过程；视频训练脚本默认37帧，HF仅见一个 video safetensors，勿假定 S/M/L 分别完整发布。两套 Python/CUDA 环境与编译 rasterizer 需求不同。基座 Wan2.1、nuScenes/Occ3D 和上游组件许可分别核实。未运行 GPU 训练或推理。

## 局限与风险

照片级视频、同高度注意力与语义体素并不证实真实三维几何、车辆碰撞、动力学或行动安全。CARLA 合成占用转视频、编辑、方向对照均为定性示例；没有真实道路闭环成功率或独立安全评测。CVF 正式 PDF 主体索引比对成功但原件直读403，会议海报 robots 限制，完整通读依据 arXiv v1 正文及补充，不宣称逐页核对接收版与正式附录。

## 结论

GenieDrive 将受控占用预报与视频外观生成解耦，带来可控条件和占用预测效率，而不是已实现物理仿真或实时驾驶。

- 按同预测时域与同视频长度比较 mIoU 和 FVD。
- 注意 VAE 重建与长期预测的指标取舍。
- 复现从公开 checkpoint 与预渲染样例开始，再判断完整 Stage1 训练复现和部署。
- 在真实数据或可验证模拟器上单独核验时序、物理状态和闭环安全。

## 关联页面

- [AnyR2V](./paper-anyr2v.md) 与 [R2V-LiDARGen](./paper-r2v-lidargen.md)：路侧观测向车载视点合成视频或点云，与自主占用预报不同。

- [生成式世界模型](../methods/generative-world-models.md)：行动条件预测和像素生成。
- [视频生成工作流](../methods/video-generation-workflow.md)：条件、去噪与输出流程。
- [OccWorld](./paper-sa-2311-16038-occworld-learning-a-3d-occupancy-world-model-for.md)：占用预报先例。
- [世界模型纵深](../../roadmap/depth-wam.md)：Stage 1 表征与动作条件预测，非 WAM 动作生成器。

## 参考来源

- [论文通读](../../sources/papers/geniedrive-arxiv-2512-12751.md)
- [项目页核查](../../sources/sites/geniedrive-project.md)
- [代码与权重](../../sources/repos/geniedrive.md)

## 推荐继续阅读

- [arXiv 正文及补充](https://arxiv.org/pdf/2512.12751v1)
- [项目页视频对照](https://huster-yzy.github.io/geniedrive_project_page/)

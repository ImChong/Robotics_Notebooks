---
type: comparison
tags:
  - computer-vision
  - perception
  - cnn
  - vit
  - backbone
  - deep-learning
  - robotics
status: complete
updated: 2027-01-01
related:
  - ../entities/paper-looped-convnext.md
  - ../entities/transformer-cv-curriculum.md
  - ../queries/robot-perception-stack-selection-loop.md
  - ../concepts/vision-transformer.md
  - ../concepts/vision-backbones.md
  - ../methods/object-detection.md
  - ../methods/channel-spatial-attention.md
  - ../queries/perception-backbone-selection.md
  - ../entities/paper-resnet-deep-residual-learning.md
  - ../entities/paper-yolo-unified-realtime-detection.md
sources:
  - ../../sources/papers/looped-convnext-arxiv-2612-37755.md
  - ../../sources/blogs/wechat_human_five_vit_intro.md
  - ../../sources/papers/resnet_arxiv_1512_03385.md
  - ../../sources/papers/vision_backbone_detection_classics.md
  - ../../sources/papers/vit_dosovitskiy_arxiv_2010_11929.md
original:
  - ../../sources/papers/resnet_arxiv_1512_03385.md
  - ../../sources/papers/vit_dosovitskiy_arxiv_2010_11929.md
summary: "CNN（ResNet 系）以卷积归纳偏置在小数据/边缘部署占优，ViT 系靠大数据与全局注意力在规模化时反超；机器人感知按数据量、分辨率/吞吐与下游迁移需求在两者间取舍。"
---

# CNN vs ViT 视觉骨干：归纳偏置与数据规模的取舍

## 一句话定义

**CNN 骨干**（以 [ResNet](../entities/paper-resnet-deep-residual-learning.md) 为代表）用 **卷积 + 残差** 自带 **局部性与平移等变** 的归纳偏置；**ViT 骨干** 把图像切成 patch token、用 **全局自注意力** 学习关系，归纳偏置弱但 **数据规模上限更高**。在机器人感知中，二者是 **检测头、分割头、策略/VLA 视觉塔** 的两条上游特征底座。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CNN | Convolutional Neural Network | 卷积神经网络，自带局部归纳偏置 |
| ViT | Vision Transformer | 图像分块 + Transformer 全局注意力骨干 |
| FLOPs | Floating Point Operations | 计算量，衡量吞吐/能耗 |
| FPS | Frames Per Second | 机载感知实时性指标 |
| SSL | Self-Supervised Learning | 自监督预训练（如 MAE / DINOv2） |
| FPN | Feature Pyramid Network | 多尺度特征融合 neck |

## 为什么重要

- **决定机载算力预算与迁移数据门槛：** CNN（ResNet 等）凭强局部归纳偏置在少量遥操作或边缘检测下更快收敛；ViT 依赖千万级以上或自监督预训练才能跨越前期过拟合区（如 ViT 原文 JFT 子集规模化试验）。
- **贯穿上游感知与下游策略输入：** 视觉骨干不仅是检测器/分割器的前置特征器，也是现代 VLA 与视觉策略的视觉编码器起点。

## 比较对象

| 骨干族 | 代表 | 核心机制 | 典型角色 |
|--------|------|----------|----------|
| **CNN** | ResNet / ConvNeXt / CSP-轻量 | 卷积 + 残差 + 层次下采样 | 边缘实时检测、小数据微调 |
| **ViT** | ViT / Swin / DINOv2 | Patch token + 多头自注意力 | 大数据规模化、通用预训练表征 |

## 核心机制与差异

| 维度 | CNN（ResNet 系） | ViT 系 |
|------|------------------|--------|
| 归纳偏置 | 强（局部性、平移等变） | 弱（位置全靠学习） |
| 数据量需求 | 中小数据即可收敛 | 小数据预训练时比算力相近的 ResNet 更易**过拟合**（原文 JFT 子集实验 90M+ 才反超），需大数据/SSL 预训练 |
| 全局上下文 | 靠堆叠加深感受野，偏局部 | 部分注意力头在最低层即关注大范围（另一些头保持局部），注意力距离随深度增加 |
| 分辨率/吞吐 | 卷积对分辨率线性友好 | 朴素注意力随 token 数 **二次** 增长 |
| 多尺度特征 | 天然层次金字塔（配 FPN 顺手） | 需 Swin/分层变体或专门 neck |
| 边缘部署 | 成熟（TensorRT/量化算子全） | 算子支持与延迟仍偏重 |
| 迁移/规模化 | 规模增益趋缓 | 数据/参数越大增益越显著 |

## 工程实践（机器人感知中的取舍）

- **机载高帧率封闭检测优先 TensorRT 量化的 CNN / ConvNeXt：** 在 Jetson 等边缘芯片与固定类目（球、锥桶、托盘）下延迟确定性更强。
- **跨场景通用表征优先冻结 DINOv2 / ViT SSL + 轻量适配头：** 若直接用全监督微调整颗 ViT，极易破坏预训练空间几何，先冻结或配合通道–空间注意力折中往往更稳。

### 决策流程总览

```mermaid
flowchart TB
  start{感知场景} --> small[数据少 / 机载实时 / 边缘芯片]
  start --> large[数据多 / 通用表征 / 服务器侧]
  small --> cnn[CNN：ResNet / 轻量 CSP\n低延迟、易量化]
  large --> vit[ViT：Swin / DINOv2\n强迁移、全局上下文]
  cnn --> head[检测/分割头 → 策略输入]
  vit --> head
```

- **机载实时检测**（[目标检测](../methods/object-detection.md)：球体/障碍/人）：优先 CNN——低延迟、量化算子成熟，分辨率提升代价可控。
- **通用预训练视觉表征**（冻结骨干喂策略）：ViT SSL（DINOv2 等）在跨场景迁移与全局语义上常更稳，契合 [视觉骨干](../concepts/vision-backbones.md) 的「预训练 → 下游」链条。
- **混合务实路线**：Swin/ConvNeXt 等把层次结构与（窗口）注意力结合，在精度—吞吐折中上常是工程默认选择。
- **不换骨干的第三条路**：CNN 阵营对「全局上下文弱」的低成本答案是[通道–空间注意力](../methods/channel-spatial-attention.md)（SE / CBAM 类模块）——在既有 ResNet 上重加权特征，参数与延迟增量都小，但拿到的是**重加权后的局部特征**，不是 ViT 那种浅层即有的全局 token 关系。数据规模不够上 ViT、又嫌 CNN 局部性太强时先试这一档。

### 循环骨干的参数与算力独立选型

[Looped ConvNeXt](../entities/paper-looped-convnext.md)（arXiv:2612.37755）将后级独立 ConvNeXt 块改为组内共享循环，保持 Tiny 展开深度及 4.46 GFLOPs 时 28.64M→11.87M 参数。分类近参数/近 FLOPs 对照 LC-U4 81.53%（9.75G）vs ViT-5 middle6 79.50%（10.11G）；各自训练 recipe 不同，静态图像生成单网格 SiT 仍略优。重复次数不会自动降低激活、延迟或提高准确率。机器人端应分开测参数量、计算、访存与任务级表征质量，不能据此直接替换 VLA 的通用视觉塔。

## 常见误区或局限

- **误区：「ViT 全面取代 CNN。」** 小数据微调、边缘部署、触觉形变图等场景，CNN/混合架构仍是主力。
- **误区：「骨干越强，机器人策略越好。」** 仿真—真机 **视觉域差距**、相机标定与时序对齐常比换骨干更致命（参见 [视觉骨干](../concepts/vision-backbones.md) 误区）。
- **局限：** 两者输出多为 **2D 特征**；6DoF 抓取/空间操作仍需深度、位姿头或 3D 骨干补充。

## 关联页面

- [Vision Transformer（概念）](../concepts/vision-transformer.md)
- [AI 架构地图](../overview/ai-architecture-map.md)
- [视觉骨干（概念）](../concepts/vision-backbones.md)
- [目标检测（方法）](../methods/object-detection.md)
- [通道–空间注意力（方法）](../methods/channel-spatial-attention.md) — CNN 侧补全局上下文的轻量档
- [感知骨干/表征选型 Query](../queries/perception-backbone-selection.md)
- [ResNet（论文实体）](../entities/paper-resnet-deep-residual-learning.md)
- [YOLO v1（论文实体）](../entities/paper-yolo-unified-realtime-detection.md)
- [Geosubprobe](../entities/paper-sa-2607-01987-geosubprobe.md) — 自监督 ViT 几何表征的 **SVD 子空间干预** 分析（DINOv2 vs MAE；ECCV 2026；已开源）

## 参考来源

- [wechat_human_five_vit_intro.md](../../sources/blogs/wechat_human_five_vit_intro.md) — human five《ViT入门》机制与微调实操归纳
- [ResNet 论文摘录（arXiv:1512.03385）](../../sources/papers/resnet_arxiv_1512_03385.md)
- [经典视觉骨干与检测文献簇](../../sources/papers/vision_backbone_detection_classics.md)
- [ViT 论文通读笔记（arXiv:2010.11929）](../../sources/papers/vit_dosovitskiy_arxiv_2010_11929.md) — 数据需求（§4.3）与注意力距离（§4.5）依据

## 推荐继续阅读

- [ViT 论文（An Image is Worth 16x16 Words）](https://arxiv.org/abs/2010.11929)
- [Swin Transformer](https://arxiv.org/abs/2103.14030)
- [DINOv2 通用视觉特征](https://arxiv.org/abs/2304.07193)

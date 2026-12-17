---
type: entity
project_id: dinov3
tags: [paper, vision-foundation-model, self-supervised-learning, dense-features, meta-ai, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2026-12-17
arxiv: "2508.10104"
venue: "Transactions on Machine Learning Research"
project: https://ai.meta.com/research/dinov3/
code: https://github.com/facebookresearch/dinov3
summary: "DINOv3 是自监督视觉骨干；以 Gram anchoring 约束图像内 patch 的相似性，缓解长期预训练中的稠密表征退化，再通过高分辨率适配和蒸馏覆盖不同算力。不是动作条件世界模型。"
related:
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../concepts/world-action-models.md
  - ./paper-gawm-compact-latent-world-action-model.md
  - ./paper-duet-dino.md
  - ../overview/rcl-awesome-wam-technology-map.md
original:
  - ../../sources/papers/dinov3_arxiv_2508_10104.md
sources:
  - ../../sources/papers/dinov3_arxiv_2508_10104.md
  - ../../sources/repos/dinov3-wm-dinov3.md
  - ../../sources/papers/rcl_awesome_wam_2508_10104_dinov3.md
---

# DINOv3: Self-Supervised Vision Foundation Models | 自监督视觉基础模型

## 一句话定义

DINOv3 用无人工任务标签的图像预训练视觉编码器，再用 Gram anchoring 保住局部 patch 之间的关系，使同一冻结骨干可为分类、分割、深度和跟踪提供表征。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SSL | Self-Supervised Learning | 利用增强视图和遮挡从无人工任务标签图像学习 |
| ViT | Vision Transformer | 把图像切成 patch token 再做注意力 |
| EMA | Exponential Moving Average | 更新自蒸馏教师；与 Gram 参照教师不是同一更新过程 |
| RoPE | Rotary Positional Embedding | 给 patch 注意力注入二维位置信息 |
| mIoU | Mean Intersection over Union | 分割指标，越高越好 |
| RMSE | Root Mean Squared Error | 深度误差指标，越低越好 |

## 为什么重要

图像分类能继续提高，不代表冻结骨干仍能区分相邻物体、遮挡边界或局部对应。DINOv3 把稠密表征的退化单独建模，给[生成式世界模型](../methods/generative-world-models.md)与 [VLA](../methods/vla.md) 提供空间特征，而不是要求它们把单个全局向量当作场景状态。

## 核心原理

1. **规模化 SSL：** 从约 170 亿图像的候选池策展出约 16.89 亿图像的 LVD-1689M，再按论文混合检索数据与公开数据。ViT-7B 以 DINO 全局自蒸馏、iBOT 遮挡 patch 目标和分布式 KoLeo 正则训练；候选池规模不是最终训练集规模。
2. **Gram anchoring：** 令同一张图中学生与参考教师的 L2 归一化局部特征分别为 X、Y，最小化 XXᵀ 与 YYᵀ 的平方 Frobenius 距离。锁的是图像内部 patch 对的相似性结构，不是每个 token 的元素值。论文从约 100 万步开始精炼，优先用早期稠密表现较好的教师初始化，精炼期间每 10k 步以当时的 EMA 教师更新 Gram 教师。
3. **高分辨率与后训练：** Gram 教师可以用两倍输入分辨率，再把特征网格双三次下采样以对齐学生；混合分辨率适配是后续训练阶段。蒸馏提供更小的 ViT 和 ConvNeXt；dino.txt 另加文本对齐，不是基础视觉骨干的动作输入。遥感变体使用 SAT-493M，不能与 Web 权重混标。

```mermaid
flowchart LR
  A["图像策展与混合采样"] --> B["ViT-7B 自监督预训练"]
  B --> C["Gram 精炼：约束 patch 相似矩阵"]
  D["参考教师：可用双倍分辨率"] --> C
  C --> E["混合分辨率适配"]
  E --> F["冻结骨干输出 CLS / patch token"]
  E --> G["小模型蒸馏与文本对齐"]
  F --> H["下游感知头或独立的动力学模型"]
```

## 实验与评测

下表使用原论文表 3、表 5。两代骨干规模和 patch 尺寸不同；表 3 分割采用相同 1,024 个 patch 对齐输入，视频 L 按各自协议设分辨率，不能把差值归因于 Gram 一项。

| 协议 | 指标 | DINOv2 ViT-g/14 | DINOv3 ViT-7B/16 |
|---|---|---:|---:|
| 冻结骨干线性探测 | ADE20k mIoU ↑ | 49.5 | 55.9 |
| 冻结骨干线性探测 | Cityscapes mIoU ↑ | 75.6 | 81.1 |
| 冻结骨干线性探测 | NYUv2 RMSE ↓ | 0.372 | 0.309 |
| 视频标签传播 | DAVIS-L J&F ↑ | 76.6 | 83.3 |

图 9 的同试验线：无 Gram、200k 教师同分辨率、200k 教师双倍分辨率的 ADE20k 为 50.3、53.6、55.7；两种 Gram 变体的 ImageNet-1k 线性 top-1 都是 88.0，基线 88.2。消融的 55.7 与最终模型表 3 的 55.9 来自不同设置，不应混报。DAVIS 标签传播从给定首帧标签出发，不是自动检测或机器人控制指标。

## 与其他工作对比

- DINOv2 是上一代视觉骨干；DINOv3 延续自蒸馏并显式约束局部关系。SigLIP 2 面向图文弱监督，不能因其在某个冻结稠密探测表落后，就推断其语言条件任务表现更差。
- [GAWM](./paper-gawm-compact-latent-world-action-model.md)、[DUET-DINO](./paper-duet-dino.md)、[FlowWM](./paper-flowwm-feature-space-stochastic-wm.md) 将视觉编码、预测动力学或规划分开设计；DINOv3 不提供动作转移。
- [PointWorld](./paper-sa-2601-03782-pointworld.md)、[RLA-WM](./paper-rcl-2605-07079-learning-visual-feature-based-world-models-via-r.md) 和 [JEPA-WMs](./paper-jepa-wms-physical-planning.md) 的任务结果归于各自完整系统；[DINO-WM](./paper-sa-2411-04983-dino-wm-world-models-on-pre-trained-visual-featu.md) 使用 DINOv2，不能作为 DINOv3 实验。

## 工程实践

- 用官方仓库的 Torch Hub 本地入口及独立获得的权重。固定 checkpoint、patch size、输入裁剪与归一化；保持 RGB 图像与相机标定的几何关系，并记录显存和端到端延迟。
- ViT-S/16 输入 224×224 有 14×14=196 个空间 token（不含 CLS 和 register token）。需要空间布局时调用 `forward_features(x)["x_norm_patchtokens"]` 或中间层接口，而非把 `model(x)` 的 CLS 输出强行 reshape。
- **下游张量接口：** ViT-S/16 通道数为 384。对已经归一化、边长为 16 的整数倍的 RGB 批次，`forward_features(x)["x_norm_patchtokens"]` 是 `[B, (H/16)×(W/16), 384]`；`model.get_intermediate_layers(x, n=1, reshape=True)[0]` 直接得到 `[B, 384, H/16, W/16]`。两者都排除 CLS 和 register token。224×224 是 14×14，448×448 是 28×28，空间 token 数是四倍，不代表整条推理链时延正好四倍。
- 面向[操作任务](../tasks/manipulation.md)，先量化手部、自遮挡和目标邻域的跨帧稳定性，再比较冻结骨干加同一策略头的成功率；不要直接拿论文分割数值替代闭环验收。

## 源码运行时序图

```mermaid
sequenceDiagram
    actor U as 用户脚本
    participant H as hubconf.py / hub.backbones
    participant V as DinoVisionTransformer
    participant W as 已获授权 checkpoint
    U->>H: torch.hub.load 本地仓库与 dinov3_vits16
    H->>V: 构造 ViT-S/16
    H->>W: 从本地路径或指定 URL 读权重
    H->>V: 加载 state_dict
    H-->>U: 返回视觉骨干
    U->>V: forward_features 传入归一化 RGB
    V->>V: PatchEmbed、CLS 与寄存 token、RoPE blocks
    V-->>U: x_norm_clstoken 与 x_norm_patchtokens
```

时序对应官方固定提交的 `hubconf.py`、`dinov3/hub/backbones.py` 和 `dinov3/models/vision_transformer.py`。正常推理的 `model(x)` 则取 CLS 分支，不默认返回整个字典。

## 结论

**DINOv3 的关键贡献不只是放大模型，而是把长期训练中的局部特征退化作为独立问题修复。**

1. 对齐 patch 网格、数据与训练预算，再用图 9 逻辑做受控 Gram 消融。
2. 按所需使用 CLS 或 patch，不把可视化的特征相似度当作度量深度。
3. 在实际硬件先比较 ViT-S/B 或 ConvNeXt；分别测编码耗时、内存和下游任务收益。
4. 将冻结视觉特征、动力学预测和闭环控制作为三个验收环节；提前核对权重和再分发条款。

## 局限与风险

视觉基准不覆盖人形多相机域、接触动力学、动作可执行性或真机安全。本次仅核对论文和源码，未运行权重。论文 §9 的 61,440 H100 GPU 小时是指定 7B 预训练的估算口径，不是本地推理成本或整个研发项目；官方代码与权重按自定义 DINOv3 License 发布，不能用通用开源许可证替代。

## 关联页面

- [世界动作模型](../concepts/world-action-models.md) · [视觉语言动作策略](../methods/vla.md) · [模型架构学习路线](../../roadmap/depth-model-architecture.md)
- [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)：保留原策展定位（070/564，Components of WAMs）。

## 参考来源

- [论文全文与一手证据归档](../../sources/papers/dinov3_arxiv_2508_10104.md)
- [官方实现、权重及许可核查](../../sources/repos/dinov3-wm-dinov3.md)
- [原 RCL 策展归档](../../sources/papers/rcl_awesome_wam_2508_10104_dinov3.md)

## 推荐继续阅读

- [DINOv3 原文 v1](https://arxiv.org/html/2508.10104v1) · [Meta 项目页](https://ai.meta.com/research/dinov3/) · [模型卡](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/MODEL_CARD.md)

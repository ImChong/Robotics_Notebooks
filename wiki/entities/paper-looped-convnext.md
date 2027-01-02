---
type: entity
project_id: looped-convnext
arxiv: "2612.37755"
project: https://looped-convnext.github.io/
code: https://github.com/LouisCroix/looped-convnext
weights: https://huggingface.co/Looped-ConvNeXt/Recognition
tags: [paper, jhu, vision-backbone, cnn, looped-model, self-supervised, flow-matching]
status: complete
updated: 2027-01-01
summary: "分层复用 ConvNeXt V2 块，以低参数量获取更大展开深度与感受野；在参数相近的分类、自监督和 hourglass 图像生成对照中占优，但并非全局胜出。"
original:
  - ../../sources/papers/looped-convnext-arxiv-2612-37755.md
sources:
  - ../../sources/papers/looped-convnext-arxiv-2612-37755.md
  - ../../sources/repos/looped-convnext.md
related:
  - ../comparisons/cnn-vs-vit-backbones.md
  - ../concepts/vision-backbones.md
  - ../methods/visual-representation-learning.md
  - ../methods/object-detection.md
  - ./paper-dinov2.md
---

# Looped ConvNeXt｜参数匹配循环视觉模型里的卷积与注意力

[论文 v1](https://arxiv.org/abs/2612.37755v1) · [项目页](https://looped-convnext.github.io/) · [代码](https://github.com/LouisCroix/looped-convnext) · [识别权重](https://huggingface.co/Looped-ConvNeXt/Recognition) · [DINO 权重](https://huggingface.co/Looped-ConvNeXt/DINO) · [生成权重](https://huggingface.co/Looped-ConvNeXt/Generation)

## 一句话定义

在各层级内循环应用同一组局部卷积块，使感受野随计算深度扩张；将参数量与计算量分开控制，为边缘视觉或共享编码器提供另一条选型路径。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CNN | Convolutional Neural Network | 局部卷积结构 |
| ViT | Vision Transformer | 图像 patch token 自注意力骨干 |
| DINO | Self-Distillation with No Labels | 自蒸馏视觉表征训练 |
| GRN | Global Response Normalization | 利用全空间统计的响应归一化 |
| FCMAE | Fully Convolutional Masked Autoencoder | 全卷积遮盖自编码预训练 |
| SiT | Scalable Interpolant Transformer | 生成模型中的 flow-matching Transformer |
| CFG | Classifier-Free Guidance | 无分类器条件引导 |
| FID | Fréchet Inception Distance | 生成质量分布距离，越低越好 |

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | 约翰霍普金斯大学（Johns Hopkins University） |
| 作者 | Chaohao Yang、Jin Hong Moon、Anand Bhattad（Yang 与 Bhattad 同等贡献） |
| 时间 | 2026-12-22，arXiv v1 |
| 任务 | ImageNet 图像分类、冻结 DINO 表征、256²类条件图像生成 |
| 许可 | 代码和HF权重公开可读；未见明确整体许可，复用需向作者核实 |

## 为什么重要

对 8GB/边缘设备，权重占用、激活峰值、计算量与实测时延是不同约束。共享循环可减少权重规模并增加迭代表征能力，但每次循环仍执行算子和访存；机器人感知还需任务级验证尾延迟与空间定位误差。

## 核心原理

设第 s 个 stage 有 d_s 个独立参数块、r_s 次 pass，实际执行 e_s=d_s×r_s。每 pass 依次运行全部 d_s 块，结果进入下一 pass；降采样只在 stage 入口做一次。

- 单块参数 p(C)=8C²+65C，单次计算 f(H,W,C)=HW(8C²+49C)（原文一个 MAC 算一个 FLOP）；总参数为固定部分加 Σ d_s p(C_s)，总计算固定部分加 Σ e_s f(H_s,W_s,C_s)。
- Tiny stage1 56×56/C=96，单块0.08M/0.25G；stage4 7×7/C=768，单块4.77M/0.23G。末级共享权重省参数更多。
- 标准Tiny的d=e=(3,3,9,3)，28.64M/4.46G；LC-11.9选d=(3,3,3,1)，r=(1,1,3,3)，e不变，11.87M/4.46G，少约59%参数。固定展开深度不自动降低训练激活存储；增加pass则增加计算。
- 理论感受野随7×7 depthwise卷积步数增长，Atto首stage六次覆盖全图；只计卷积路径，GRN本已含全空间统计。有效感受野按输入梯度半质量面积统计。
- DINO以EMA teacher与student同结构做自监督，冻结后评估全局向量或局部空间图。PCA的mask与部件readout来自不同循环阶段，属于选例可视化，非全量分割精度。
- 生成模型采用相同hourglass布局、只在8×8 latent grid循环；ConvNeXt各块state只活在单次denoiser evaluation，时间t/class/pass条件调节，解码输出速度场。早停需要中间flow-matching loss。

## 流程总览

```mermaid
flowchart TD
  A["输入 224x224 图像"] --> B["Stride 4 stem"]
  B --> C["Stage 1: d1 个块重复 r1 次"]
  C --> D["降采样一次"]
  D --> E["Stage 2: d2 个块重复 r2 次"]
  E --> F["降采样一次"]
  F --> G["Stage 3: d3 个块重复 r3 次"]
  G --> H["降采样一次"]
  H --> I["Stage 4: d4 个块重复 r4 次"]
  I --> J["稠密表征读出"]
  I --> K["池化、归一化、分类头"]
  J --> L["冻结特征探针与下游适配"]
```

三阶段小模型可省略第四级，生成另走32→16→8→16→32 hourglass。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant L as Recognition launcher
  participant T as imagenet trainer
  participant M as RecurrentCNN
  participant S as RepeatedStage
  participant B as ConvNeXtV2Block
  L->>T: ARR1 distinct blocks, ARR2 passes, ImageNet
  T->>M: Image batch
  M->>M: Stem
  loop Per active stage
    M->>S: Current feature map
    loop Every execution group
      S->>B: Reuse block weights, per-call DropPath
      B-->>S: Residual feature map
    end
    S-->>M: Stage outputs and optional diagnostics
    M->>M: Downsample once if next stage exists
  end
  M->>M: Average pool and normalize
  M-->>T: Head logits and diagnostics
  T->>T: Cross entropy, optimizer, evaluate
```

对应 recognition 下官方训练 launcher、imagenet_recurrent_cnn_official.py 与 recurrent_cnn.py，复用同一组模块而非复制参数。DINO、生成各走专用训练入口。

## 实验与评测

| 对照 | 作者结果 | 必要条件 |
|---|---|---|
| ImageNet1K 224² | LC-U4 81.53% / 9.75G vs middle-loop ViT-5 六次79.50% / 10.11G | 11.87M vs11.40M，300epochs，两个family训练recipe不同 |
| 迭代收益 | LC-U1→U6 79.62→81.55%，U4比U6仅少0.02pp、少32.9% FLOPs | 分别独立训练，固定11.87M |
| 更多独立块 | Stage3 1×9→3×3：79.89→80.95% | 4.46G不变，9.46M→11.87M |
| DINO300 epochs | 20-NN 67.72% vs66.66%，linear 70.59% vs66.81% | 3.39M/3.74M，3.10G/5.04G，六pass，骨干不含头；冻结后有标签评估 |
| 生成 hourglass | ConvNeXt3×4：18.93/3.80 FID vs SiT6×4：24.97/4.67 | 无/有CFG，w=1.75，约104M，800K updates、250-step SDE、50K samples；18.28/19.79G每次denoiser |
| 生成 isotropic | ConvNeXt3×4：22.34/5.19 vs SiT3×4：21.86/5.11 | 单16² grid，约104M、800K；SiT略优 |
| LC-A早停 | 最后checkpoint stage3 6→5次：76.314→76.276%，4.40→3.93G | 固定权重/分类头，非所有模型均成立 |
| 生成早停 | 850K exit模型4→3次：guided FID-10K 6.19→6.51，18.28→15.74G | 有额外exit-loss；50-step ODE、10K图；无CFG FID24.07→27.40 |

## 结论

循环卷积在论文比较的参数区间内拥有较好的参数—计算—准确率折中，但优势随层级布局、训练配方和任务变化。

- 联合选择独立块数和pass，不应把所有层都压成同一块。
- 边缘模型选型同时记参数、精度、计算、激活与实际p50/p95/p99，不能由FLOPs直接宣布时延更低。
- 训练时设置合适pass和出口监督；额外pass可能降低精度，不应假定循环自动收敛。
- DINO结果可作为机器人感知编码器小模型对照，但先做定位、遮挡、视角、反光、下游成功率及延迟验收。
- 生成实验仅256²静态类条件图像，未证明机器人世界模型的时间、三维或接触一致性。

## 工程实践

- 官方公开仓含分类、DINO、生成训练评估入口；HF三个模型仓共57个safetensors（约8.78GB）。作者自有代码和权重未明确授权，generation/NOTICE明确限制分发，不能视同商用开源。详见[源码归档](../../sources/repos/looped-convnext.md)。
- 官方感受野统计9/9 CPU用例、隔离的两项NumPy理论用例通过，83份Python源码AST通过；缺torch未运行生成CPU测试与模型。
- 复现时固定分辨率、batch及硬件，测延迟/峰值内存/算子耗时；50Hz控制链的视觉预算只占20ms周期的一部分，将迟到输出和末端策略/通信计入，不用4.46G代替50Hz实测。

## 与其他工作对比

ImageNet-1K 分类中，LC-U4 在参数量和前向算量相近的配置下得分高于循环 ViT-5，两个骨干使用各自的训练配方。与 SiT 比较图像生成时，需分别报告多尺度结构和单尺度网格的结果。前者的 FID 更有利于 Looped ConvNeXt，后者由 SiT 略占优。

## 局限与风险

- 参数接近但训练配置（batch/LR/验证crop等）不同；不能概括到所有参数尺度、数据、硬件；普通同参数前馈ConvNeXt有更少计算。
- 理论卷积覆盖不等于实际几何辨别；形状偏好不随pass单调提高，ViT在部分模糊/像素化测试更稳。
- 生成单网格SiT构成反例，hourglass具有precision/recall/sFID折中，未提供跨seed统计。
- 未给真机、硬件延迟、下游机器人结果；本次未独立复现模型基准。

## 关联页面

- [CNN vs ViT](../comparisons/cnn-vs-vit-backbones.md) · [视觉骨干](../concepts/vision-backbones.md)
- [视觉表征学习](../methods/visual-representation-learning.md) · [DINOv2](./paper-dinov2.md)
- [目标检测](../methods/object-detection.md)：可作为下游机器人感知对照，原论文未报告目标检测指标。

## 参考来源

- [论文全文及证据](../../sources/papers/looped-convnext-arxiv-2612-37755.md)
- [源码和权重核查](../../sources/repos/looped-convnext.md)

## 推荐继续阅读

- [ConvNeXt V2](https://arxiv.org/abs/2301.00808)
- [DINOv1](https://arxiv.org/abs/2104.14294)
- [SiT](https://arxiv.org/abs/2401.08740)

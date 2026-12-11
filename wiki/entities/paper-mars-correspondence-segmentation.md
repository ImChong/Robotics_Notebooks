---
type: entity
project_id: mars-correspondence-segmentation
arxiv: "2612.02457"
code: https://github.com/RawmanticAI/MARS1.0
project: https://dyfffffer.github.io/mars/
tags: [paper, uestc, segmentation, perception, visual-representation]
status: complete
updated: 2026-12-10
summary: "把图像正点的坐标与采样外观结合，用联合 ViT 与 DPT 解码相应目标掩码，并用合成高分辨率 MARSET 提升细边界监督。"
original:
  - ../../sources/papers/mars_arxiv_2612_02457.md
sources:
  - ../../sources/papers/mars_arxiv_2612_02457.md
  - ../../sources/repos/rawmanticai-mars1.md
related:
  - ../methods/robot-visual-perception.md
  - ../methods/visual-representation-learning.md
  - ./paper-sam2.md
---

# MARS：基于对应匹配的提示式分割｜MARS: Segment Anything via Correspondence Matching

## 一句话定义

每个正点同时提供目标位置和当前位置的图像外观，让模型在整张图上找与提示相符的区域，并预测一个目标掩码。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SAM | Segment Anything Model | MARS 复用其冻结图像编码器 |
| ViT | Vision Transformer | 让图像 token 与视觉提示 token 联合交互 |
| DPT | Dense Prediction Transformer | 汇集多层图像特征生成稠密掩码 |
| mBIoU | Mean Boundary Intersection over Union | 评价掩码边界的平均交并比 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 四川大学、RAWMANTIC（成都元三维科技）、天津大学、电子科技大学、博洛尼亚大学 |
| 版本 | arXiv:2612.02457v1，2026-12-01 |
| 目标 | 给定图像与一个目标的正点，输出单掩码 |

精确的目标掩码可作为[机器人视觉感知](../methods/robot-visual-perception.md)上游；但即便提示点落在目标里，细腿、把手开孔或相邻实例仍容易被错误合并。这篇工作关注如何用点处特征补足位置提示，属于[视觉表征学习](../methods/visual-representation-learning.md)的读法，不替代三维定位。

## 核心原理

1. 冻结的 SAM ViT-H 编码图像，DPT 上采样分支与局部 RGB 卷积分支在四分之一尺寸融合，为细杆、空洞与边缘保留局部细节。
2. 从同一稠密特征在正点坐标双线性采样，叠加位置编码为视觉提示；也把融合特征投影成图像 token。两套 token 一起进入 ViT，DPT 掩码头汇聚多个深度的输出做密集预测。
3. MARSET 以 Unreal Engine 渲染十个场景，用 3D 资产 ID 产生像素对齐掩码；原生分辨率 1920×1080，约 104 万图片对应 3433 万图像–掩码对。训练裁切后抽取 1–10 个前景点，以 BCE 和 Dice 损失训练剩余模块。

```mermaid
flowchart LR
  I["输入 RGB 图像"] --> E["冻结 SAM 图像编码"]
  I --> C["局部 RGB 卷积分支"]
  E --> F["上采样并融合四分之一尺寸特征"]
  C --> F
  P["同一个目标的正点"] --> V["采样局部外观并加入点位置"]
  F --> V
  F --> T["投影图像 token"]
  V --> B["联合 ViT 信息传播"]
  T --> B
  B --> D["多层 DPT 稠密解码"]
  D --> M["单目标掩码"]
```

## 源码运行时序图

按[作者公开快照 bc1c223](https://github.com/RawmanticAI/MARS1.0/tree/bc1c223b9833ce1c77a2721c293ebca9850bc7aa) 的 Python predictor 入口核对：

```mermaid
sequenceDiagram
  autonumber
  participant U as Python 调用方
  participant P as MarsPredictor
  participant M as MARS
  participant D as 联合 ViT 与 DPT
  U->>P: set_image 传原图 RGB
  P->>P: 保持纵横比缩放、补边并归一化
  P->>M: encode_images
  M-->>P: SAM 与 RGB 融合特征缓存
  loop 同一图像的正点交互
    U->>P: predict 传原图坐标中的正点
    P->>P: 转换到模型画布并校验正点
    P->>M: decode_prompts 复用缓存
    M->>D: 联合处理视觉提示与图像 token
    D-->>P: 掩码 logits
    P-->>U: 去补边、恢复原图大小、返回二值掩码及概率
  end
```

`set_image` 会清除旧图缓存；`predict` 默认阈值 0.5，输出单掩码及前景概率，无 SAM 式额外掩码质量分。源码只接受正点，不能把负点当作「排除这个邻居」的接口。

## 评测与对比

- 四个通用数据集对三种方法给同样的真值前景点。HQSeg-44K 上 5 点时，MARS 84.10/76.68（mIoU/mBIoU），低于 HQ-SAM 的 86.46/77.97；100 点时 MARS 达 88.20/81.62，高于 HQ-SAM 的 84.78/76.14。不能将这种多正点优势直接外推到单点。
- 跨领域四组使用五个正点；另设 PerSeg 单样本协议，先用冻结 DINOv2 在参考图和查询图间匹配来找至多五个查询点，再运行 MARS，报告 93.26 mIoU 和 81.28 mBIoU。此处不是模型不借参考就能认出查询对象。
- [SAM 2](./paper-sam2.md)的流式视频记忆和 MARS 的同图外观提示解决不同问题；这里的结果不证明跨帧身份一致。

## 工程实践

作者仓库包含 Python、CLI、Notebook 和可选 ONNX 导出，权重由 Hugging Face 提供链接。先固定相机、图像缩放及提示策略，分别记录少点、加点、歧义邻居和薄结构表现；用同一图像重复点击可复用特征缓存。未运行 GPU、ONNX 或真机。

## 局限与风险

标准评测点击来自真值前景，不能代表用户随手点或机器从语义目标自动找点的成功率。单目标静态分割也不能代替视频跟踪、实例计数或三维接触验证。代码采用 Apache-2.0；模型、上游数据和资产条款需分开核对。

## 结论

MARS 的关键不是增加提示种类，而是让正点自带外观，再用稠密上下文消解目标边界。

- 少点时保留 HQ-SAM 作为对照，多点时分开统计区域和边界。
- 评测里记清点来自前景真值、用户还是跨图匹配。
- 将原图坐标与有效缩放区域一起保留，别用补边区输出计算质量。

## 关联页面

- [机器人视觉感知](../methods/robot-visual-perception.md)
- [视觉表征学习](../methods/visual-representation-learning.md)
- [SAM 2](./paper-sam2.md)
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md)

## 参考来源

- [论文与项目核对档案](../../sources/papers/mars_arxiv_2612_02457.md)
- [官方实现和推理入口](../../sources/repos/rawmanticai-mars1.md)

## 推荐继续阅读

- [项目页：边缘示例、MARSET 与提示数对比](https://dyfffffer.github.io/mars/)

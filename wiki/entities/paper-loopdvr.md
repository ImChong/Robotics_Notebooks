---
type: entity
project_id: loopdvr
arxiv: "2611.32067"
project: https://siruuui.github.io/LoopDVR/
code: https://github.com/Intellindust-AI-Lab/LoopDVR
tags: [paper, computer-vision, transformer, object-detection, model-compression]
status: complete
updated: 2026-12-20
summary: "LoopDVR 在骨干和查询解码器内分组复用 Transformer 权重，保留计算深度；LoopDet-S 在 COCO val2017 为 7.0M 参数、50.9 box AP，但并未减少前向算量。"
original: ../../sources/papers/loopdvr-arxiv-2611-32067.md
sources:
  - ../../sources/papers/loopdvr-arxiv-2611-32067.md
related:
  - ../methods/object-detection.md
  - ../methods/ai-model-compression.md
  - paper-rcl-2508-10104-dinov3.md
---

# LoopDVR：用循环 Transformer 实现高效密集视觉识别 / LoopDVR: Looped Transformer for Efficient Dense Visual Recognition

## 一句话定义

LoopDVR 不删掉网络深度，而是在一组相邻层中重复调用同一组 Transformer 权重，再用各层独立的小适配器区分深度，减少独立参数。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| DVR | Dense Visual Recognition | 此文包括目标检测、实例分割和人体姿态估计 |
| ViT | Vision Transformer | 视觉骨干 |
| AP | Average Precision | 表中分别衡量检测框、实例掩码或关键点 |
| GFLOPs | Giga Floating-Point Operations | 作者计入的浮点运算规模，不是运行速度 |

## 为什么重要

参数、峰值显存和每帧耗时是三条不同的验收指标。这个[模型压缩](../methods/ai-model-compression.md)案例在[目标检测](../methods/object-detection.md)中减少了权重与实测峰值分配，但不保证减少算量或加速。

## 核心原理与方法

- 用参考模型的图像 patch 表征余弦距离对相邻层分组；骨干末层独立，让倒数两层仍提供互补特征。每组共享块从参考模型该组最后一层初始化，每次调用后用独立的残差 Loop Adapter。
- 用检测微调后的 [DINOv3](paper-rcl-2508-10104-dinov3.md) 作为冻结教师，先蒸馏视觉骨干。学生末层经投影，对齐教师最后两层拼接的 patch 特征；不是用每个中间层逐层监督。
- 多尺度混合编码器接共享查询解码器，循环细化参考框。用 COCO 标注分别训练检测、掩码和人体关键点；表示分组与蒸馏发生在训练阶段，不是推理时动态跳过计算。

```mermaid
flowchart LR
  A["预训练 ViT 与参考解码器"] --> B["按表示距离划分相邻层"]
  B --> C["组末权重初始化，末层独立"]
  C --> D["共享块与逐层 Loop Adapter"]
  T["冻结 DINOv3 教师特征"] --> E["视觉骨干蒸馏"]
  D --> E
  E --> F["混合编码器与共享查询解码器"]
  F --> G["COCO 检测、分割、人体关键点训练"]
```

## 实验评测与对比

COCO val2017，论文表 1：**ECDet-S → LoopDet-S**，参数 **9.8M → 7.0M（表报下降 29%）**，检测框 AP **51.7 → 50.9（少 0.8 AP）**；同表 DEIMv2-S 则是 9.7M、50.9 AP。约 28% 指各规模、各任务相对对应 EdgeCrafter 参考模型的总体量级，不是每一条比较都恰好 28%。

| 指标 | ECDet-S | LoopDet-S |
|---|---:|---:|
| PyTorch 峰值分配（MiB） | 21.3 | 15.9 |
| GFLOPs | 50.0 | 53.0 |
| 延迟（ms） | 1.51 | 1.62 |

峰值分配与延迟来自作者在 RTX 4090 D、FP16、批量 1、640 × 640 的测量（附录 B.1），不含其他应用的显存负担，不可外推至 RTX 3070、端侧平台或训练。共享块仍要执行同样的逻辑层数，额外算量主要来自适配器（附录 E）。不同任务仍有涨跌：LoopSeg-L 掩码 AP 47.1 → 48.1；LoopPose-L 关键点 AP 73.5 → 72.9，不能和检测框 AP 混为一谈。

## 工程实践

固定源码中的 LoopDet-S 主干组大小为 2、2、2、3、2、1，也就是 12 个逻辑层用 6 个独立块；解码器两组各 2 层。公开入口是 `tools/infer.py` 和 `tools/eval_coco.py`，前者是单图可视化，后者 README 默认 FP32、批量 4，不等于论文速度测量配置。需使用匹配模型 ID 的发布权重；本次未运行模型或复测数据。

### 源码运行时序图

按固定提交的 `tools/infer.py`、`loopdvr/build.py`、`inference.py`、`models/looped_vit.py` 与 `models/detection.py` 核对。

```mermaid
sequenceDiagram
  participant CLI as 单图入口
  participant V as LoopedViT
  participant H as 混合编码器
  participant D as 检测解码器
  CLI->>CLI: 读配置，严格加载匹配权重，缩放并归一化 RGB
  CLI->>V: 输入 640 × 640 张量
  loop 12 个逻辑层
    V->>V: 调用所在组的共享块和本层适配器
  end
  V->>H: 融合所选层特征并提供多个尺度
  H->>D: 拼接特征并选取候选查询
  loop 4 个查询细化层
    D->>D: 按组复用权重，更新参考框
  end
  D-->>CLI: 返回分数与预测框
  CLI->>CLI: 映射到原图并保存标注图
```

## 结论

当部署受权重规模或峰值分配限制、又希望保留模型深度时可考虑 LoopDVR；如果首要瓶颈是帧时延或算量，应在目标设备上重新测量，而不是用参数量推断。

## 局限与风险

- 官方已公开推理与 COCO 评估代码和权重入口，固定提交未见论文完整训练入口。网页演示不是 COCO 复现。
- 论文未验证机器人闭环收益；COCO box AP 不能替代上机的漏检、延迟、跟踪稳定性或控制成功率。

## 关联页面

- [目标检测](../methods/object-detection.md)
- [模型压缩](../methods/ai-model-compression.md)
- [DINOv3](paper-rcl-2508-10104-dinov3.md)
- 选用权重复用检测器时，同时测检测精度、参数存储与目标设备延迟。相关判据见[机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md)。

## 参考来源

- [原论文、项目页与固定源码](../../sources/papers/loopdvr-arxiv-2611-32067.md)

## 推荐继续阅读

- [论文附录 B.1 与 E：显存／延迟口径及运算量拆解](https://arxiv.org/pdf/2611.32067v1)

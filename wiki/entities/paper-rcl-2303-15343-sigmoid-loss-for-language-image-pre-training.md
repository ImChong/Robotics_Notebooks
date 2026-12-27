---
type: entity
project_id: siglip
tags: [paper, vision-language, contrastive-learning, siglip, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2026-12-26
arxiv: "2303.15343"
venue: "ICCV 2023"
code: https://github.com/google-research/big_vision
summary: "SigLIP 将图文对齐改成独立配对 sigmoid 二分类，省去 softmax 全局归一化，以较小 batch 获得强图文表示；SmolVLA 通过 SmolVLM2 继承其视觉编码器。"
original: ../../sources/papers/siglip_arxiv_2303_15343.md
sources:
  - ../../sources/papers/siglip_arxiv_2303_15343.md
  - ../../sources/papers/rcl_awesome_wam_2303_15343_sigmoid-loss-for-language-image-pre-trai.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
  - ./paper-smolvla.md
---

# Sigmoid Loss for Language Image Pre-Training（SigLIP）

Xiaohua Zhai、Basil Mustafa、Alexander Kolesnikov、Lucas Beyer（Google DeepMind Zürich），ICCV 2023 Oral。[arXiv v4](https://arxiv.org/abs/2303.15343v4) / [Big Vision](https://github.com/google-research/big_vision)。原站内该页为 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) 第 088/564 篇、Components of WAMs 策展入口；本次在同一节点用原文与官方代码更新，而非重复建页。

## 一句话定义

SigLIP 让每一组图文嵌入独立判断是否匹配，不需要像 CLIP 那样在整个 batch 上归一化相似度。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| SigLIP | Sigmoid Loss for Language Image Pre-training | 成对 sigmoid 图文预训练 |
| LiT | Locked-image Text Tuning | 冻结图像塔、训练文本塔 |
| ViT | Vision Transformer | 图像编码器 |
| VLA | Vision-Language-Action | 视觉语言动作策略 |
| R@1 | Recall at 1 | 检索首位召回率 |

## 为什么重要

视觉语言对齐可以在比大规模 softmax 对比预训练更小的 batch 条件下训练。SmolVLA 通过 SmolVLM2 使用 SigLIP 图像编码器；图文表征对应感知输入，不直接预测机器人关节。

## 核心原理

给 B 对图像和文本，各自编码并 L2 归一化为 xᵢ、yⱼ。匹配的 (i=j) 标签 zᵢⱼ=+1，其他为 −1。Algorithm 1 的 logit 是 sᵢⱼ=exp(t')·xᵢ·yⱼ+b，损失为 −Σ log sigmoid(zᵢⱼ sᵢⱼ)/B。与 softmax 分别沿图像、文本轴归一化不同，每项可独立累积。默认 exp(t')=10，b=-10 用于缓解大量负对导致的初始化偏置。假负样本仍可能存在。

设备内 batch b=B/D 时，论文 Fig.1 的分块算法在设备间轮流交换文本嵌入并累积对比项，瞬时矩阵可从 B² 降至 b²，仍需遍历所有有效配对，不能声称总计算量线性。

## 流程总览

```mermaid
flowchart TD
    A["配对图像和文本"] --> X["ViT 图像塔与 L2 归一化"]
    A --> Y["Transformer 文本塔与 L2 归一化"]
    X --> L["点积乘温度并加偏置"]
    Y --> L
    L --> S["对角正例，其余负例"]
    S --> M["逐对 log-sigmoid，按 B 归一化"]
    M --> U["更新双塔参数"]
```

## 评测指标与损失函数对比

原文 arXiv v4 表格，均为作者报告视觉任务而非机器人成功率。

| 实验条件 | 指标 |
|---|---|
| SigLiT g/14 冻结预训练图像塔，L 文本塔，4 TPU-v4 两天，20k batch | ImageNet zero-shot 84.5% |
| SigLIP B/16 从零，32 TPU-v4 五天 | ImageNet zero-shot 73.4% |
| SigLIP B/16，9B 已见样本，4k batch | sigmoid 68.4% / softmax 66.6% |
| 同一 9B 设置，32k batch | 73.4% / 72.9% |
| 同一 9B 设置，307k batch | 71.6% / 72.6% |
| 扩展训练的 mSigLIP B，36 语言 XM3600 | T→I R@1 42.6% / I→T 54.1% |

SigLiT 18B 样本下 32k batch 达 84.6%，1024k 为 84.7%（Table 8）；不是越大越好。Table 1 首行表中 79.8%、正文及表注 79.7%，不要混用。四芯片结果不是从零训练同等模型。

## 工程实践

### 源码运行时序图

固定 Big Vision 提交 7f662cea36eedf97ec34719202edfe3f1953de5b，训练入口为 `big_vision/trainers/proj/image_text/siglip.py`（JAX/Flax），不是机器人评测入口。其文件头明确分块 shard_map 仍为 TODO；当前代码通过 jnp.dot 得 logits，逐行累加负 log-likelihood，再全局平均。

```mermaid
sequenceDiagram
    participant T as siglip.py update_fn
    participant E as two_towers.Model
    participant J as loss_fn
    participant O as Optax
    T->>E: model.apply 双塔编码
    E-->>J: zimg ztxt 与温度偏置
    J->>J: dot 和正负标签 log_sigmoid
    J-->>T: loss 与 value_and_grad
    T->>O: tx.update 和 apply_updates
```

代码及权重映射公开、Apache-2.0；WebLI 训练数据不是完整可复现的公开资产，当前未实际运行 TPU 训练。核验时使用自己的图文对测试检索而不是直接对动作评分。

## 结论

独立 sigmoid 配对的收益与分块内存节省、训练资源及负例组合有关。SmolVLA 视觉塔采用其表征，动作生成另由 flow matching 完成。

## 常见误区与局限

- 不要把图文匹配 loss 当成 VLA 的动作生成 loss。
- 小 batch 优势不等于任意负例过滤或任意数据噪声均鲁棒；所有负对仍带来二次计算。
- 论文 §4.10 的人工噪声试验不证明任意真实机器人环境泛化；预训练权重不保证真实操作能力。

## 关联页面

- [世界动作模型索引](paper-rcl-wam-robot-learning-control-survey.md) / [技术地图](../overview/rcl-awesome-wam-technology-map.md)
- [SmolVLA](./paper-smolvla.md) / [VLA](../methods/vla.md)
- [生成式世界模型](../methods/generative-world-models.md) / [操作](../tasks/manipulation.md) / [移动](../tasks/locomotion.md)

## 参考来源

- [SigLIP 原文归档](../../sources/papers/siglip_arxiv_2303_15343.md)（17 页 v4，附录 A–F）
- [ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhai_Sigmoid_Loss_for_Language_Image_Pre-Training_ICCV_2023_paper.pdf)
- [官方训练器](https://github.com/google-research/big_vision/blob/7f662cea36eedf97ec34719202edfe3f1953de5b/big_vision/trainers/proj/image_text/siglip.py)
- [既有 RCL 策展来源](../../sources/papers/rcl_awesome_wam_2303_15343_sigmoid-loss-for-language-image-pre-trai.md)

## 推荐继续阅读

- [SmolVLA](./paper-smolvla.md)
- [VLA](../methods/vla.md)

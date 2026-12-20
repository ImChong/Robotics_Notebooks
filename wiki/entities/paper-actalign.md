---
type: entity
project_id: paper-actalign
arxiv: "2612.21677"
project: https://lydia-yang.github.io/ActAlign/
code: https://github.com/Lydia-yang/ActAlign
status: complete
updated: 2026-12-20
tags: [robot-learning, manipulation]
summary: "VLA 的视觉语言表征不一定保留相机位姿、机器人初始状态等与控制相关的信息。ActAlign 用现有示范动作监督特征，不额外标注。"
original: ../../sources/papers/actalign-arxiv-2612-21677.md
sources:
  - ../../sources/papers/actalign-arxiv-2612-21677.md
related:
  - ../methods/vla.md
  - ../methods/star-vla.md
---

# ActAlign：用动作重建对齐视觉语言表征 / ActAlign: Action-Aware Representation Alignment for Generalizable Vision-Language-Action Models

## 一句话定义

VLA 的视觉语言表征不一定保留相机位姿、机器人初始状态等与控制相关的信息。ActAlign 用现有示范动作监督特征，不额外标注。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| UTS | University of Technology Sydney | 悉尼科技大学 |
| VLA | Vision–Language–Action | 视觉语言动作模型 |
| CLS | Classification Token | 取作全局表征的词元 |

## 为什么重要

普通的物体语义正确不代表动作也正确。同一把手从不同角度观察，需要结合机器人状态判断怎样接近。

## 方法与核心原理

训练时把 VLM 中与动作块等长的 CLS 表征投影后重建示范动作；对齐分支和扩散动作头共享动作解码器。训练同时优化对齐与动作生成；部署时仍由动作头输出动作块，不输入示范的真值动作。

```mermaid
flowchart LR
  A["图像和指令"] --> B["视觉语言编码"] --> C["动作隐空间"] --> D["扩散动作头与共享解码器"] --> E["动作块"]
```

### 公开实现的推理时序

```mermaid
sequenceDiagram
  participant C as starVLA 客户端
  participant P as predict_action
  participant V as Qwen-VL
  participant A as 动作头
  C->>P: 图像和任务指令，可选机器人状态
  P->>V: 构建输入并读取隐藏状态
  P->>A: 隐藏状态和可选状态
  A-->>P: 归一化动作块
  P-->>C: 动作块
```

源码入口为 [QwenGR00TDifAction.py](https://github.com/Lydia-yang/ActAlign/blob/185084e1a93544d38a74dba294f11a35c787987a/code/model/framework/QwenGR00TDifAction.py#L299-L354)。

## 评测与对比

论文表 3 的常规 LIBERO 平均为 96.8%，高于同骨干 QwenGR00T 的 96.4%，但低于不同模型 VLA-Adapter 的 97.3%。表 5 的 UR 臂相机变化为 9/10，对同骨干基线 5/10；机器人初始状态变化 6/10 对 3/10。

## 结论

ActAlign 的重点是显式对齐动作相关表征。

- 比较相同数据和动作头条件。
- 单看分布内结果不足以判断迁移。
- 区分真实机器人和仿真扰动。

## 工程实践

复核迁移时分别测相机变化、初始关节位姿变化和新物体；保持基线使用相同骨干，避免把预训练差异归给对齐模块。

## 局限

UR 真机抓放和补充的 Dobot 推块都是小样本，不能推出任意相机变化或工位均适用。附录开抽屉按官方 15 cm 阈值时，ActAlign 42.4%，低于 QwenGR00T 的 50.2%；阈值放宽才逆转。源码是接入 starVLA 固定提交的包替换，并非独立部署发行版；未运行训练或真机。

## 关联

- [纵深路线](../../roadmap/depth-vla.md)

- [相关方法](../methods/vla.md)
- [对照方法](../methods/star-vla.md)

## 参考来源与继续阅读

- [arXiv v1 全文](https://arxiv.org/html/2612.21677v1) · [作者项目页](https://lydia-yang.github.io/ActAlign/) · [作者仓库](https://github.com/Lydia-yang/ActAlign) · [原文核对记录](../../sources/papers/actalign-arxiv-2612-21677.md)。

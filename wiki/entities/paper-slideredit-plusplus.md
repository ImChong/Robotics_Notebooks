---
type: entity
project_id: slideredit-plusplus
arxiv: "2610.14253"
project: https://armanzarei.github.io/SliderEditPlusPlus/
tags: [paper, image-editing, flow-matching, lora, adobe-research, university-of-maryland]
status: complete
updated: 2026-12-28
summary: "SliderEdit++ 将语义图像滑块的中间轨迹纳入训练，以速度/语义中点、谱范数及多滑块解耦减少突变；SlideBench 综合评分 0.8116。"
related:
  - ../methods/generative-data-augmentation.md
  - ../methods/video-generation-workflow.md
  - ./paper-flow-matching-generative-modeling.md
  - ./paper-dinov2.md
original:
  - ../../sources/papers/slideredit-plusplus-arxiv-2610-14253.md
sources:
  - ../../sources/papers/slideredit-plusplus-arxiv-2610-14253.md
---

# SliderEdit++：Improved Slider Trajectories in Instruction-Based Image Editing

[论文 v2](https://arxiv.org/abs/2610.14253v2) · [项目主页](https://armanzarei.github.io/SliderEditPlusPlus/) · [预留代码仓（Coming soon）](https://github.com/ArmanZarei/SliderEditPlusPlus)

## 一句话定义

在指令式编辑模型的 LoRA 权重滑块上直接约束中间生成轨迹，而非只训练编辑与不编辑两个端点，使用户能更平滑地调节独立语义属性。

## 英文缩写速查

| 缩写 | 全称 | 说明 |
|---|---|---|
| LoRA | Low-Rank Adaptation | 低秩权重增量 |
| PPS | Partial Prompt Suppression | 部分指令抑制目标 |
| STLoRA | Selective-Token LoRA | 按指令 token 位置加载权重 |
| MP | Monotonic Progression | 语义编辑强度单调性 |
| VLM | Vision-Language Model | 按相邻图像判断变化 |
| ODE | Ordinary Differential Equation | Euler 积分采样 |

## 为什么重要

相比离散的整图重绘，连续编辑可在相同场景下采样可控的变化幅度，提升数据增强可解释性；仍需检验动作与几何标注是否有效。

## 核心信息

| 项目 | 核对内容 |
|---|---|
| 机构 | Adobe Research、University of Maryland |
| 作者 | Arman Zarei、Sayan Nag、Bryan Wang、Franck Dernoncourt、Varun Manjunatha、Nedim Lipka、Soheil Feizi、Samyadeep Basu |
| 版本 | arXiv v2，2026-10-14；当前仅核实预印本，不以截图确认会议录用 |
| 骨干 | FLUX-Klein 4B；每线性层 rank 32 LoRA，冻结 DINOv2-L |
| 训练 | 1000 updates，Adam 4e-5，global batch 32，8×H100 |
| 基准 | SlideBench：7 大类，57 子类 × 5 样本 = 285；每滑块评估 8 个位置 |
| 开放 | 官方仓当前仅 README Coming soon；项目页代码和 benchmark 都 Coming Soon。无可用权重、数据、执行入口或根许可证 |

## 核心原理

原始 SliderEdit 学习在强度 alpha=1 时抵消目标文本指令，alpha=0 时保留底座完整编辑效果。注意论文内部参数方向是抑制强度，和用户界面增大编辑效果的方向可能相反。两个端点正确，不代表中间值稳定。

1. 速度空间：随机取 alpha1、alpha2，令中点速度接近两端均值，端点 stop-gradient。
2. 语义空间：用单步干净图像估计经过冻结 DINOv2，作同样的中点约束，减少视觉突变。
3. 谱范数：限制各层低秩更新的最大奇异值平方，减少对滑块变化的敏感性，不必依靠 early stopping。
4. 多指令：STLoRA 在各自主指令 token 上控制抑制，把两种指令产生的速度差向量的绝对余弦相似度压低。正交只是在训练空间的偏好，并非严格语义独立保证。

```mermaid
flowchart TD
  I["原图、指令、噪声和时间"] --> B["冻结 FLUX-Klein 底座"]
  B --> PPS["指令抑制端点监督"]
  B --> M["随机两个滑块值及中点"]
  M --> V["速度空间中点"]
  M --> D["DINOv2 语义空间中点"]
  M --> S["低秩权重谱范数"]
  PPS --> LOSS["训练 LoRA"]
  V --> LOSS
  D --> LOSS
  S --> LOSS
  O["多指令速度方向去相关"] --> LOSS
  LOSS --> RUN["输入图像、指令、滑块与可选 mask"]
  RUN --> OUT["少步 Euler 生成编辑图像"]
```

## 源码运行时序图

当前未发布可执行源码，不能绘制真实函数调用时序。论文 Algorithm 1 是训练过程而非部署代码；推理路径为输入图/指令/LoRA strength → Euler 去噪（默认 8 步）→ 图像解码；mask 版本最后 2 步将区域外 latent 换成同噪声水平原图。不是在所有像素上做强度线性插值。

## 工程实践：实验结果与条件

| 指标 | 论文表格 |
|---|---|
| 单滑块综合评价 | 0.6847（VeloEdit）→0.8116，约 +18.53% 相对增益 |
| 同骨干消融 | 原始 0.7209 → 全正则 0.8116（表 2） |
| 多滑块 | 综合 0.7097→0.8811；解耦平均相似性指标 0.9854→0.9869（表 3） |
| 人评 | 图 8(a) 64% 选择本法；图 8(b) 同训练基线对比 74% |
| 生成步数 | 表 4 报 T=8/4/2/1 分别 0.7942/0.8013/0.7995/0.7822，保留该消融与表 1 口径而不混用 |
| 速度 | 作者图 1 报相对已有滑块方法约 3–20 倍，使用少步底座，不是单独正则带来的推理加速 |

## 局限

## 与其他工作对比

表 1 的 VeloEdit 对照展示整体配方差异，表 2 的同骨干消融用于估计训练正则的贡献。速度比较还要计入各方法的生成步数。

MP 是 GPT-5、Claude Opus 4.8 相邻帧成对判断；均匀性用 LPIPS、CLIP、SigLIP、DINOv2 特征距离标准差的指数变换乘 VLM 终点编辑强度，避免静止输出刷高分。解耦用非目标属性对齐分数的变化代理；附录 C 承认其对细粒度变化不敏感。Camera 类仍较困难。基准只衡量图像编辑，不验证动作可行性或物理一致性。

## 结论

- 端点监督不足以保证中间轨迹连续。
- 速度、视觉特征、权重谱约束互补；多滑块显式降低方向重叠。
- 同骨干消融将速度优势和训练正则收益分开。
- 具身数据可借鉴受控光照/外观增强，但必须独立核验相机几何、物体姿态、接触与原动作标签。
- 当前只有论文与演示，不能直接复现；未进行模型推理或机器人实验。

## 关联页面

- [生成式数据增强](../methods/generative-data-augmentation.md)
- [视频生成工作流](../methods/video-generation-workflow.md)
- [Flow Matching](./paper-flow-matching-generative-modeling.md)
- [DINOv2](./paper-dinov2.md)

## 参考来源

- [原文及源码开放状态归档](../../sources/papers/slideredit-plusplus-arxiv-2610-14253.md)

## 推荐继续阅读

- [Flow Matching](./paper-flow-matching-generative-modeling.md)：连续速度场。
- [生成式数据增强](../methods/generative-data-augmentation.md)：控制变量与标注有效性。

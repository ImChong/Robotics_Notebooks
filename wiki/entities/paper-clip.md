---
type: entity
tags:
- paper
- vlm
- contrastive-learning
- vision-language
- openai
- multimodal
- deep-learning
- foundation-model
status: complete
updated: 2027-01-02
arxiv: '2103.00020'
code: https://github.com/openai/CLIP
original:
- ../../sources/papers/clip_arxiv_2103_00020.md
- ../../sources/repos/openai-clip.md
related:
- ./paper-llava.md
- ./paper-dinov2.md
- ./paper-openvla.md
- ./paper-rcl-wam-robot-learning-control-survey.md
- ./paper-as-2303-08774-gpt-4-technical-report.md
- ../overview/rcl-awesome-wam-technology-map.md
- ../methods/vla.md
- ../methods/generative-world-models.md
- ../overview/vla-wm-reading-roadmap-14-papers-technology-map.md
- ../concepts/multimodality-basics.md
- ../overview/multimodal-llm-development.md
- ../entities/transformer-cv-curriculum.md
sources:
- ../../sources/papers/clip_arxiv_2103_00020.md
- ../../sources/blogs/wechat_embodied_ai_lab_vla_wm_reading_roadmap_2026-09-02.md
- ../../sources/repos/openai-clip.md
- ../../sources/courses/transformer_cv_applications_syllabus.md
- ../../sources/papers/rcl_awesome_wam_ref_6f620ba80d9567d982a6_learning-transferable-visual-models-from.md
- ../../sources/papers/rcl_awesome_wam_catalog.md
- ../../sources/repos/awesome-world-action-models-rcl.md
summary: CLIP（arXiv:2103.00020，OpenAI）：图文对比预训练对齐双编码器；VLA 视觉–语言对齐基石。openai/CLIP 已开源。模型实体见 clip.md。
project_id: clip
authors:
  - "Alec Radford"
  - "Jong Wook Kim"
  - "Chris Hallacy"
  - "Aditya Ramesh"
  - "Gabriel Goh"
  - "Sandhini Agarwal"
  - "Girish Sastry"
  - "Amanda Askell"
  - "Pamela Mishkin"
  - "Jack Clark"
  - "Gretchen Krueger"
  - "Ilya Sutskever"
---

# CLIP：自然语言监督下的可迁移视觉模型

**CLIP**（*Learning Transferable Visual Models From Natural Language Supervision*，[arXiv:2103.00020](https://arxiv.org/abs/2103.00020)，[代码](https://github.com/openai/CLIP)）由 **OpenAI** 提出：用超大规模图文对做 **对比学习**，让匹配图像与文本在嵌入空间靠近。模型/工程实体见 [clip](#项目资源与工程补充)；**本页是论文 canonical 节点**。

> 署名核对（2027-01-02）：[arXiv:2103.00020v1 作者元数据](https://arxiv.org/abs/2103.00020v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**先把「看见」和「读到」拉到同一空间，VLA 才谈得上用语言条件化视觉。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CLIP | Contrastive Language-Image Pre-Training | 本工作 |
| VLM | Vision-Language Model | 后续多模态模型族 |
| ZS | Zero-shot | 无任务微调的分类/检索 |
| SigLIP | Sigmoid Language-Image Pretraining | 语言对齐后继 |

| InfoNCE | InfoNCE Loss | 对比损失形式 |
| ViT | Vision Transformer | 常用视觉塔 |
| Text Enc | Text Transformer | 文本编码器 |

## 为什么重要

- 纳入 [VLA/WM 阅读路线](../../sources/blogs/wechat_embodied_ai_lab_vla_wm_reading_roadmap_2026-09-02.md) 的视觉–语言基座。
- 几乎所有早期 VLA 都直接或间接用 CLIP / 其变体作视觉塔。
- 零样本识别支撑「训练未见物体」叙事（见 [RT-2](./paper-rt-2.md)）。
- **已开源** 推理接口。

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | 开放人工智能（OpenAI） |
| **结构** | 图像编码器 + 文本编码器 |
| **损失** | 双向对比交叉熵 |
| **能力** | 零样本分类与开放词汇检索 |
| **开源** | **已开源** [openai/CLIP](https://github.com/openai/CLIP) |

## 核心原理与机制

- **WIT（WebImageText）数据集与对称对比目标**：围绕 500,000 条查询从公开网页采集 **4 亿**组（图像, 文本）对。相比逐词预测图像字幕（VirTex），在批内做对称图文对比匹配将零样本迁移学习效率提升约 **12×**。图像与文本编码器经线性投影与 $L_2$ 归一化得到 $I_e, T_e \in \mathbb{R}^{N\times d_e}$，计算带可学习对数温度标量的余弦相似度矩阵，对行与列分别计算对角线交叉熵损失并取平均。
- **双塔骨干族**：图像侧覆盖 5 个 ResNet（含 ResNet-D 改进、抗锯齿 blur pooling 与注意力池化）和 3 个 ViT（`ViT-B/32`、`ViT-B/16`、`ViT-L/14` 及高分辨率版 `ViT-L/14@336px`）；文本侧为 12 层 512 宽因果掩码 Transformer（BPE 序列，取 `[EOS]` 激活投影）。

### 流程总览

```mermaid
flowchart LR
  img[图像批次 I_1..I_N] --> ie[图像编码器 ResNet / ViT + 线性投影]
  txt[文本批次 T_1..T_N] --> te[文本 Transformer + 线性投影]
  ie --> sim[余弦相似度矩阵 * exp t]
  te --> sim
  sim --> ce[批内对称对比交叉熵损失]
```

## 评测与指标

基于旗舰 `ViT-L/14@336px`（原文 Table 1、Fig. 4–7、Section 4–5）：

- **零样本分类与少样本等价性**：ImageNet 零样本准确率 **76.2%**（Top-5 **95%**，匹配全监督 ResNet50 而无需 128 万标注样本）；在 27 个数据集零样本对比 ResNet50 线性探针中 **16/27** 胜出（STL10 **99.3%**、Kinetics700 **+14.5%**），但在精细空间计数与距离任务落后（KITTI Distance **-34.0%**、CLEVRCounts **-18.2%**）；平均相当于同特征空间 **4-shot** 线性探针。
- **自然分布偏移鲁棒性**：在 7 个分布偏移基准上相对已有 ImageNet 模型最高缩减 **75%** 相对落差（ImageNet-R **88.9%**、ObjectNet **72.3%**、ImageNet-A **77.1%**）。
- **机器人侧局限**：优势在于开放词汇语义与动词/场景鲁棒性，但几何与接触细节弱于 [DINOv2](./paper-dinov2.md)。

## 结论

**CLIP 证明了在 4 亿级图文对上采用简单对称对比目标即可学得强零样本迁移与分布外鲁棒视觉表征，奠定了 VLA 视觉–语言语义对齐底座。**

- 对比学习比闭合图像标签监督更适合开放世界语义对齐，解释了为何视觉塔能泛化到未见物体名称。
- 同等计算预算下 CLIP-ViT 的表征迁移效率约为 CLIP-ResNet 的 **3×**，实际应用优先复用官方预训练 ViT 权重。
- 精细操作仍需要几何与空间特征，单 CLIP 视觉塔往往不足——[OpenVLA](./paper-openvla.md) 等后续工作常以 SigLIP + DINOv2 双塔补齐。
- 提示模板（Prompt Engineering）与候选词表会剧烈影响零样本分类与偏见输出，1-shot/2-shot 线性微调有时反而低于零样本。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    actor Dev as 调用脚本
    participant Clip as clip/clip.py
    participant Model as model.py (build_model)
    participant Vis as model.visual (ViT / ResNet)
    participant Txt as model.encode_text
    Dev->>Clip: load(name, device, jit=False)
    Clip->>Clip: _download(SHA256 校验权重) 与 torch.load
    Clip->>Model: build_model(state_dict)
    Clip-->>Dev: model 与 _transform(input_resolution)
    Dev->>Clip: tokenize(texts) 生成 [SOS..EOS] 矩阵
    Dev->>Vis: model.encode_image(preprocess(img))
    Dev->>Txt: model.encode_text(tokens)
    Vis-->>Dev: L2 归一化图像特征与余弦 logits
```

> 核对依据（2026-12-10）：[`openai/CLIP@d05afc43`](https://github.com/openai/CLIP/tree/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6) · [`clip/clip.py`](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/clip/clip.py)、[`README.md`](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/README.md)。

## 工程实践

| 项 | 建议 |
|----|------|
| 权重与骨干 | 优先复用官方预训练 `ViT-B/16` 或 `ViT-L/14@336px`（比 ResNet 效率高约 3×） |
| 提示工程 | 使用上下文模板（如 `"A photo of a {label}."`）并做多模板特征集成以消除歧义 |
| 机器人接入 | 明确前向延迟预算；几何抓取/接触任务需叠加空间特征或与动作头联合微调 |

## 局限与风险

- **空间与计数短板**：深度、距离估计（KITTI -34.0%）与细粒度计数（CLEVRCounts -18.2%）并非 CLIP 训练目标，不能直接替代几何度量模块。
- **验证集共适应与数据偏见**：网页图文噪声与刻板印象会进入下游模型（论文 Section 5 报告 FairFace 属性误判风险），部署前需做词表与安全过滤。
- **不是动作策略**：CLIP 仅提供图文对齐表征，不能直接输出闭环机器人动作。

## 与其他工作对比

| 工作 | 相对本页 |
|------|----------|
| [DINOv2](./paper-dinov2.md) | 自监督几何特征更强 |
| [LLaVA](./paper-llava.md) | 冻结 CLIP + 投影 + LLM 指令微调 |
| [OpenVLA](./paper-openvla.md) | 双塔消费 CLIP 后继 |
| [RT-2](./paper-rt-2.md) | 把对齐后的 VLM 接到动作 |

## 项目资源与工程补充

### 核心原理

双塔分别编码图像与文本，同一配对拉近、非配对推远；推理时用文本提示当分类器权重。

```mermaid
flowchart LR
  IMG["视觉输入"] --> ENC["视觉编码/桥接"] --> LLM["语言侧/头"] --> OUT["文本/掩码/分数"]
  TXT["文本/指令"] --> LLM
```

### 工程实践

| 项 | 建议 |
|----|------|
| 权重 | 优先官方或 Hugging Face 发布 |
| 微调 | 指令数据质量优先；可用 LoRA |
| 机器人 | 明确延迟预算；重模型可云端核验 |

### 局限与风险

幻觉、错误 grounding、许可与安全过滤必须单独评估；开源状态以项目页为准，部署前核查权重协议。

## 关联页面

- [LLaVA 论文实体](./paper-llava.md)
- [DINOv2](./paper-dinov2.md)
- [OpenVLA](./paper-openvla.md)
- [GPT-4 Technical Report](./paper-as-2303-08774-gpt-4-technical-report.md)
- [Awesome World-Action Models（RCL）](./paper-rcl-wam-robot-learning-control-survey.md)
- [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- [VLA/WM 14 篇路线](../overview/vla-wm-reading-roadmap-14-papers-technology-map.md)
- [VLA 方法](../methods/vla.md)
- [Generative World Models](../methods/generative-world-models.md)
- [多模态基础](../concepts/multimodality-basics.md)
- [多模态 LLM 路线](../overview/multimodal-llm-development.md)
- [BLIP-2](./paper-blip2.md)
- [Transformer CV 课程策展](../entities/transformer-cv-curriculum.md)
- [零样本目标导航（Zero-Shot Object Navigation）](../tasks/zero-shot-object-navigation.md) — 文本–图像相似度可作为开放词汇目标语义线索；定位、可达性与控制仍需其他模块。

## 推荐继续阅读

- [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
- [openai/CLIP](https://github.com/openai/CLIP)

## 参考来源

- [clip_arxiv_2103_00020](../../sources/papers/clip_arxiv_2103_00020.md)
- [openai-clip](../../sources/repos/openai-clip.md)
- [具身智能研究室 VLA/WM 阅读路线](../../sources/blogs/wechat_embodied_ai_lab_vla_wm_reading_roadmap_2026-09-02.md)
- [Transformer 视觉应用课程大纲](../../sources/courses/transformer_cv_applications_syllabus.md)
- [RCL Awesome WAM 策展摘录](../../sources/papers/rcl_awesome_wam_ref_6f620ba80d9567d982a6_learning-transferable-visual-models-from.md)
- [RCL Awesome WAM 列表总表](../../sources/papers/rcl_awesome_wam_catalog.md)
- [RCL Awesome WAM 仓库归档](../../sources/repos/awesome-world-action-models-rcl.md)

---
type: entity
project_id: drivemm
arxiv: "2412.07689"
project: https://zhijian11.github.io/RoboTron-Drive/
code: https://github.com/zhijian11/RoboTron-Drive
weights: https://huggingface.co/DriveMM/DriveMM
status: complete
updated: 2026-12-30
tags: [paper, sysu, meituan, autonomous-driving, multimodal, benchmark]
summary: "DriveMM 将 SigLIP、两层 MLP 与 Llama-3.1 8B 统一为多视角图像/视频驾驶语言模型，四阶段课程及跨数据 QA 规则增强；六基准整体分数均优于作者对比，非道路闭环验证。"
original: ../../sources/papers/drivemm-arxiv-2412-07689.md
sources:
  - ../../sources/papers/drivemm-arxiv-2412-07689.md
  - ../../sources/repos/drivemm.md
  - ../../sources/sites/drivemm-project.md
related:
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/visual-representation-learning.md
  - ../methods/robot-visual-perception.md
  - ./paper-nuinstruct.md
---

# DriveMM：全任务多模态自动驾驶理解模型

## 一句话定义

让同一个视觉语言模型识别摄像头方位、图像和视频类型，通过统一问答训练执行驾驶语义感知、预测和规划描述，而不是按每个数据集单独训练一套模型。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| LMM | Large Multimodal Model | 大规模多模态模型 |
| SigLIP | Sigmoid Loss for Language Image Pre-training | 视觉语言对齐编码器 |
| MLP | Multi-Layer Perceptron | 视觉向量到语言嵌入的投影 |
| QA | Question Answering | 问答训练 |
| BEV | Bird's-Eye View | 鸟瞰图 |
| MAE | Mean Absolute Error | 坐标等回归误差 |

## 核心信息

- **论文：** [arXiv:2412.07689v1](https://arxiv.org/abs/2412.07689v1)，2024-12-10 提交。
- **作者：** Zhijian Huang、Chengjian Feng（共同一作）、Feng Yan、Baihui Xiao、Zequn Jie、Yujie Zhong、Xiaodan Liang、Lin Ma。
- **机构：** 中山大学深圳校区、美团。
- **项目页：** [DriveMM](https://zhijian11.github.io/RoboTron-Drive/)；[官方代码（现名 RoboTron-Drive）](https://github.com/zhijian11/RoboTron-Drive)；[模型权重](https://huggingface.co/DriveMM/DriveMM)。

## 为什么重要

传统专用驾驶问答训练按数据集分离，视角与输出标注坐标差异会影响新场景泛化。DriveMM 用显式视角提示和一致的坐标表示减少接口不一致，并用跨数据课程学习促进共享表示；但仍是生成语言与结构化文本的驾驶理解模型，不能直接视为高频控制或端到端实车安全系统。

## 核心原理与流程总览

```mermaid
flowchart LR
    A["单或多视角图像、视频，LiDAR投影图"] --> B["SigLIP 384 图像编码"]
    B --> C["两层 MLP / 视频 2×2 空间池化"]
    D["编号输入与相机位置、数据类型提示"] --> E["Llama-3.1 8B"]
    C --> E
    E --> F["感知/预测/规划解释的文本"]
    G["图文对齐"] --> H["单图预训练"]
    H --> I["多能力预训练"]
    I --> J["六驾驶数据增强和标准化"]
    J --> E
```

- 图像或视频按时间和视角编码；LiDAR 点云先投到 BEV 或 range-view 图像，不是直接处理点云 token。将视觉特征经2层 MLP 投向语言嵌入，视频按2×2空间池化减 token；输入提示列举相机方向和模态，提升对空间语义的区分。
- QA 以 GPT-4o-mini 改写及抽样转选择题，统一对象标记中的相机 ID、坐标到0–100；原标签语义须保留，不能把改写数量当独立路况。
- 课程四段：① LCS-558K 对齐只训练投影器（1 epoch，batch512、LR1e-3）；② 3M单图+143K语言数据全参训1 epoch（batch256、视觉2e-6、投影器与 LLM 1e-5）；③ 1.5M单图、760K多图、501K单视角视频、145K多视角视频，含感知任务（多视图每视角5帧，1 epoch）；④ 六驾驶数据增强/标准化后约1.5M全参微调，batch 与 LR 同阶段②。论文训练序列长度8192，不等同 checkpoint 的最大位置容量。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant S as demo_image / demo_video
    participant B as model.builder
    participant U as mm_utils
    participant A as llava_arch
    participant L as LlavaLlamaForCausalLM
    S->>B: load_pretrained_model
    S->>U: process_images and preprocess_llama3
    S->>L: generate with images and modalities
    L->>A: prepare_inputs_labels_for_multimodal
    A->>A: vision tower, projector, video pool, insert visual embeddings
    A-->>L: inputs_embeds
    L-->>S: autoregressive token generation and batch_decode
```

固定仓库官方 demo 用 `cuda:0`、图像 tensor FP16、贪心生成，max_new_tokens=4096；发布配置 BF16、Llama 32层/4096隐藏维、SigLIP SO400M patch14-384、两层 GELU projector、视频 bilinear pool。HF API 8,449,517,088 BF16 参数/四个分片约16.90GB，未下载或运行 GPU；RTX3070 8GB 不能直接 BF16 全量载入。通用 LLaVA 训练模块存在，但 README 标注 DriveMM 专用训练数据、训练/评估代码未发布，不将通用脚手架当可复现训练配方。

## 实验评测与对比

| 六数据集 (论文表3) | Specialist | Drive-OV | DriveMM |
|---|---:|---:|---:|
| CODA-LM Average | 63.62 | 63.32 | 64.18 |
| MAPLM Average | 71.76 | 74.94 | 76.67 |
| DriveLM Average | 60.02 | 59.84 | 61.30 |
| LingoQA Lingo-Judge | 60.80 | 70.10 | 69.20 |
| OmniDrive Average | 46.40 | 49.22 | 50.25 |
| NuInstruct Average | 20.13 | 41.75 | 46.30 |

作者论文声称六基准13项任务达到 SOTA，但表3并非所有单项或与所有基础线比较最佳（例如 LingoQA Drive-OV70.10>69.20，CODA General specialist55.04>52.94，DriveLM Accuracy Drive-OV79.38>76.09）。更准确表述：六个整体分数均高于作者选择的对应 specialist；相对 Drive-OV 为5/6。NuInstruct Average=max((Accuracy+mAP+BLEU−MAE)/4,0)，指标分别64.71/39.04/83.00/1.56，复算46.2975；非单一成功率。原始 NuInstruct 固定版本测试16,129条，与本文16,147条口径不同，需核对版本/数据处理。

零样本 BDD-X 698驾驶视频，GPT-4o 评估动作描述和解释，DriveMM43.10、最佳单专家39.67（+3.43分），不代表实车行驶成功。表5加入视角提示+QA改写+标准化+多能力预训练，NuInstruct 33.71→34.51→34.77→42.44→46.30；标准化贡献+7.67分。表6混合六数据集相对同架构单一数据训练，各整体分都提高，但不隔离训练规模/计算预算。

## 工程实践与局限

- 具身系统可借鉴视角标签、数据标准化与多任务评测；多视角 token 容量与推理延迟还须实测。论文未报告闭环成功率、道路碰撞、控制输出周期或量化的实车部署。
- GitHub 根 Apache-2.0、HF 模型卡 Apache-2.0；Llama 3.1 原始权重与各训练数据仍有各自许可和使用条件，商业前独立核对。未公开作者完整数据和评分脚本，不能将 benchmark 分数当独立复现。
- 模型返回文本，规划补充需要几何/行为约束与独立安全层；相机名字符串并不自动证明各视角时空校准正确。

## 结论

DriveMM 是自动驾驶 MLLM 多数据集统一训练和驾驶场景理解的候选参考，适合研究视觉输入格式、问答规范与跨任务迁移；须将离线语言指标同车辆实际动作结果分层验收。

## 关联页面

- [AI 基准评估](../methods/ai-benchmark-evaluation.md)
- [视觉表征学习](../methods/visual-representation-learning.md)
- [机器人视觉感知](../methods/robot-visual-perception.md)
- [NuInstruct](./paper-nuinstruct.md)：驾驶问答训练数据之一。
- [具身模型测评纵深](../../roadmap/depth-embodied-eval.md)：Stage 1。
- 将多视角驾驶问答纳入认知层评测，再单独选择策略执行协议。[具身评测基准选型闭环](../overview/hub-embodied-eval-benchmark.md)

## 参考来源

- [论文通读](../../sources/papers/drivemm-arxiv-2412-07689.md)
- [代码与权重](../../sources/repos/drivemm.md)
- [项目页核查](../../sources/sites/drivemm-project.md)

## 推荐继续阅读

- [arXiv PDF 含附录](https://arxiv.org/pdf/2412.07689v1)
- [官方模型、推理示例](https://github.com/zhijian11/RoboTron-Drive)

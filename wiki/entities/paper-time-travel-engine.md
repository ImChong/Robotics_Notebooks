---
type: entity
project_id: time-travel-engine
code: https://github.com/LilTiger/Time-Travel-Engine
status: complete
updated: 2026-12-30
tags: [paper, pku, zju, llm, language-model, representation, inference, evaluation]
summary: "TTE 估计四个时代的残差流锚点，以 PCA 与局部插值和推理期激活干预调节历史语体及时代相容知识；六模型12组均正 Mantel 相关，但不代表精确年代、事实真实性或统一连续时间轴。"
original: ../../sources/papers/time-travel-engine-emnlp-2026.md
sources:
  - ../../sources/papers/time-travel-engine-emnlp-2026.md
  - ../../sources/repos/time-travel-engine.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/ai-benchmark-evaluation.md
  - ./paper-language-guided-representation-editing.md
---

# Time Travel Engine（TTE）：语言模型残差流中的历史时代操控

## 一句话定义

在固定模型权重和相同任务提示下，根据四个时代的隐藏状态估计激活方向，再在推理中干预残差流，观察输出语体与时代知识边界是否改变。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| TTE | Time Travel Engine | 时代级激活干预框架 |
| CAA | Contrastive Activation Addition | 对比激活加法 |
| CMP | Chronological Manifold Projection | 时间序列流形投影 |
| PCA | Principal Component Analysis | 主成分分析 |
| FLR | Future Leakage Rate | 未来时代实体泄漏率 |
| PR | Precision Rate | 时代相容实体比例 |
| BIC | Bayesian Information Criterion | 模型比较准则 |
| CPC | Cross-Period Competition | 跨时代竞争式实体归类 |

## 核心信息

- **论文：** [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.417/)，[PDF](https://aclanthology.org/2026.findings-emnlp.417.pdf)，Findings of EMNLP 2026，8786–8812，DOI 10.18653/2026.findings-emnlp.417。
- **作者：** Jingmin An、Wei Liu、Qian Wang、Fang Fang。
- **机构：** 北京大学、浙江大学。
- **代码与数据：** [LilTiger/Time-Travel-Engine](https://github.com/LilTiger/Time-Travel-Engine)，公开六个 Python 脚本及六个 JSONL，未见 LICENSE、完整历史文本语料、分类器、全部实验产物或新权重。

## 为什么重要

把语义变化变成对固定模型的可测干预，而不是仅靠提示词改变输出。对具身模型的启发是将潜变量干预和独立行为验收分开；它是语言模型实验，不是控制器、世界动作模型或物理时间预测。

## 核心原理与流程总览

```mermaid
flowchart LR
    A["固定任务与四时代提示"] --> B["提取各层答案残差均值"]
    C["历史语料隐藏状态"] --> D["集成方向"]
    B --> D
    B --> E["CAA 时代方向"]
    D --> F["PCA 与局部曲线拟合"]
    E --> F
    F --> G["选定五层，并按激活范数调节"]
    E --> G
    G --> H["固定提示生成"]
    H --> I["语体、FLR、PR及独立质量"]
    F --> J["风格去除和跨语言对齐对照"]
    J --> G
```

- Old/Middle/Early Modern/Modern 坐标0/1/2/3，是序数锚点，不等于日历间隔；中、英文时代定义不同。CAA 在最多128个最终回答 token 上计算目标减现代的均值，排除提示和思考；历史语料128-token切块，集成 CAA α=0.6，论文 EnsCMP α=0.7。
- CMP 用 PCA 和曲线拟合测试局部中间位置，不做超时代外推。五层通过 Fisher×probe、干预后概率优势及损失惩罚的评分固定；单位方向加到残差，剂量约为激活 L2 的5–15%。
- 去除五维 PCA 风格子空间或五维瓶颈 MLP 自编码器的近似风格成分；四锚点 Procrustes 对齐测试跨语言方向可达性，不证明语言/文化等价。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant E as time_vector_extraction.py
    participant V as CAA and CMP
    participant S as shared_config.py
    participant M as pretrained decoder
    participant W as validation scripts
    E->>M: era-charter prompts and answer activations
    E->>V: method_a_caa and method_c_cmp
    V-->>W: per-layer NPY and top-k JSON
    W->>S: SharedVectorLoader and SharedModulator
    S->>M: forward hook and generation
    W->>M: CPC conditional scores
    W-->>W: judgment and metrics
```

实际源码默认只运行 CAA、CMP，非完整论文所有对照；二次多项式拟合不保证四锚点精确插值。公开代码共享 hook 使用 batch/token 平均的 L2 范数。完整历史语料与分类器文件并未随仓库发布，不能保证论文全量复现。

## 实验评测与对比

主文 Qwen2.5-14B-Base，另外五个 decoder：Qwen2.5-14B-Instruct、Llama3.1-8B-Instruct、Gemma2-9B-Instruct、Qwen3-30B-A3B-Instruct、Qwen3-4B-Thinking。12个模型-语言组合 Mantel r 均正，11/12 优于严格聚类，但仅5/12优于有序阶梯；留出1900s–1990s十个年代，整体 Spearman 0.566，5/12校正后显著。

| Qwen2.5-14B-Base 评测 | 对照 | 干预 |
|---|---:|---:|
| 知识边界 FLR CAA→EnsCMP | .338 | .260 |
| 知识边界 PR | .362 | .607 |
| 跨语言对齐 FLR CAA→EnsCMP | .701 | .196 |
| 跨语言对齐 PR | .146 | .371 |
| 去估计风格方向 EnsCMP FLR | .172 | .179 |
| 去估计风格方向 PR | .737 | .763 |

三目标时代平均，任务协议不同不可直接混合。非线性去风格平均 PR .281 低于 PCA .289；在随机化层模型里可以出现 FLR=0、PR=1 而生成不连贯。主文表定义与发布代码均需查清歧义实体/空输出：代码 CPC 最高与次高得分差不足0.3则弃判，空有效集返回0；低 FLR 单独不足以证明好。盲评120对，Claude偏好43 TTE、44提示、33平局；不证明输出质量优势。

## 工程实践与局限

- 官方报告单 Apple Silicon 512GB 统一内存、约344设备小时，现成模型不更新权重。仅发布部分脚本/数据，并非可直接加载的独立时光模型。README 安装依赖未固定，代码和数据未见许可文件。
- 六个 JSONL 共600非空行，同比 README；原始语料与训练好的分类器不在固定树中，默认抽取入口只做CAA/CMP。
- 区分可以读出时代信息与行为实际可控（mBERT probe 1.0 但 PR .017），局部插值与具体年代预测、模型自己的时代归类与外部史实验证。跨语言可能改变输出语言；时代偏差及安全对齐可退化。
- 本次只进行六份 Python AST 和六项 CPU 模拟 CPC 断言，不运行大模型；未获得独立历史事实评测。不得当作资料可信性或真机能力认证。

## 结论

历史语料留下可干预的粗粒度有序几何，度量间隔与行为效应依赖具体模型、语言和解码方式。好看的投影不等于连续时间轴，生成时代风格也不是事实正确。

## 关联页面

- [模型推理与服务](../methods/ai-model-serving-inference.md)
- [AI 基准评估](../methods/ai-benchmark-evaluation.md)
- [Language-Guided Representation Editing](./paper-language-guided-representation-editing.md)：具身表征编辑的不同任务与验证协议，非相同方法。
- [模型架构纵深](../../roadmap/depth-model-architecture.md)

## 参考来源

- [论文通读](../../sources/papers/time-travel-engine-emnlp-2026.md)
- [源码与数据核查](../../sources/repos/time-travel-engine.md)

## 推荐继续阅读

- [ACL 正式版全文](https://aclanthology.org/2026.findings-emnlp.417.pdf)
- [官方源码](https://github.com/LilTiger/Time-Travel-Engine)

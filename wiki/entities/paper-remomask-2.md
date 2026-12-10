---
type: entity
project_id: remomask-2
tags: [paper, motion-generation, retrieval-augmented]
status: complete
updated: 2026-12-08
arxiv: "2609.08365"
venue: "arXiv 2026"
project: https://aigeeksgroup.github.io/ReMoMask-2/
code: https://github.com/AIGeeksGroup/ReMoMask-2
original:
  - ../../sources/papers/remomask_2_arxiv_2609_08365.md
related:
  - ./paper-remomask.md
  - ../overview/visual-focus-data-efficiency-10-papers-technology-map.md
  - ../methods/imitation-learning.md
  - ../methods/diffusion-motion-generation.md
  - ../methods/genmo.md
  - ../methods/hy-motion-1.md
  - ../concepts/motion-retargeting-pipeline.md
  - ../concepts/motion-data-quality.md
sources:
  - ../../sources/papers/remomask_2_arxiv_2609_08365.md
  - ../../sources/repos/remomask-2.md
  - ../../sources/blogs/wechat_embodied_station_visual_focus_10_papers_2026-09-09.md
summary: "在动作生成器的预量化潜空间建检索库，用蒸馏后的轻量投影器对齐文本；单阶段掩码生成，不再单独跑残差网络。"
---

# ReMoMask-2：潜空间检索增强掩码动作生成 | Latent Retrieval-Augmented Masked Motion Generation

## 一句话定义

ReMoMask-2 将人体动作参考库建在生成器自己的预量化潜空间，让文本投影到同一空间检索，再用一次掩码生成阶段合成人体动作。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| HBM | Hierarchical Bidirectional Momentum | 分层双向动量检索训练，二代用作排序教师 |
| SSTA | Semantic Spatial-Temporal Attention | 在时空动作词元中融合检索动作、描述和原提示 |
| TSM | Topology Structured Masking | 训练时按人体部位语义相关性调整掩码 |
| RVQ-VAE | Residual Vector Quantized Variational Autoencoder | 使用分层残差码本编码和解码人体动作 |

## 为什么重要

第一代的检索表征与生成词元来自不同的编码空间。二代把取回的动作改为生成器原生的潜表示，也让检索到的文本可以参与注意力 Value 路径；显式的残差细化网络省掉了，但仍有多次掩码填充，不是一次网络前向。

## 核心原理与方法

冻结 RVQ-VAE（残差量化自编码器），提取动作预量化特征，池化并归一化作为余弦检索键。用冻结 HBM 教师的候选排序蒸馏约 157 万参数的投影器，使 CLIP 文本特征可以检索该库。查到的动作向量和经同一投影器转换的配套文本向量经过适配后进入生成器；原提示仍属 CLIP 空间，不直接进入 Value。TSM 是训练策略；部署只合成基础码本词元。

```mermaid
flowchart LR
    D["动作库"] --> E["冻结 RVQ-VAE 提取预量化特征"]
    E --> K["池化归一化建库"]
    H["冻结 HBM 候选排序"] --> P["蒸馏文本投影器"]
    T["文本提示"] --> P
    P --> R["余弦检索"]
    K --> R
    R --> M["SSTA 融合，掩码迭代生成基础词元"]
    M --> V["RVQ 解码人体关节运动"]
```

## 实验与评测

| 基准 | 第一代 FID（统一协议复跑） | 二代 FID | 二代 Top-1 R-Precision |
| --- | ---: | ---: | ---: |
| HumanML3D | 0.123 | 0.042 | 0.528 |
| KIT-ML | 0.562 | 0.138 | 0.457 |
| SnapMoGen | 27.816 | 13.174 | 0.788 |

数据取自 v1 表 IV 的 20 次评估均值。二代在 KIT-ML 与 SnapMoGen 的 FID 为表内最低；HumanML3D 不宣称超过全部非检索方法。该结果是人体动作特征分布比较，不是真机指标。附录中的用户研究明确以第一代 ReMoMask 命名。

## 基线对比与消融

- **检索表征：** HumanML3D 上固定生成器与融合设计，两个检索流留在原语义空间时 FID 0.109，只改动作库为 0.098，只改检索文本为 0.101，两者都对齐为 0.042。
- **检索相关性：** 同一个已部署模型，正确参考、打乱配对与随机邻居的 FID 为 0.042、0.048、0.056。去掉所有检索为 0.055，与随机邻居在论文区间内不可区分；不是“随便拿参考也有效”。
- **细化与速度：** 二代加回残差细化后 FID 为 0.068，高于不加的 0.042。论文效率比较是在单张 2080 Ti 上对 100 个样本计平均端到端推理时间，计入检索，不是传感器到电机的延迟。

## 工程实践

官方 `demo.py` 的 HumanML3D 示例提供固定权重、数据库、查询投影器和统计量；还要准备 CLIP，导出 MP4 需 ffmpeg，完整评估另需要上游数据及评估模型。默认检索 1 个近邻、10 步掩码采样。固定版本已对照发布清单，未实际运行 GPU 推理。

## 源码运行时序图

以下对齐 `AIGeeksGroup/ReMoMask-2 @ 48abb7a` 中 `demo.py` 主入口、编码检索器 `ZeRetriever` 与两分支生成器的实际调用链路：

```mermaid
sequenceDiagram
    participant D as demo.py
    participant R as ZeRetriever
    participant M as 基础层 aux 与二维 MaskTransformer
    participant V as RVQVAE
    D->>R: 用 CLIP 编码并投影文本查询
    R->>R: 余弦排序并按原动作 ID 去重
    R-->>D: 返回投影后的描述及动作向量
    D->>M: 传入文本，二维分支附加检索条件
    M-->>D: 返回两个分支的基础码本词元
    D->>V: forward_decoder 解码基础层
    V-->>D: 返回标准化特征
    D->>D: 反归一化，恢复关节，保存 NPY 和可选 MP4
```

## 局限与风险

库内缺相近动作时收益会下降；基础层解码放弃高层码本的逐样本细节。在 HumanML3D、SnapMoGen 上，二代相对第一代的多模态指标下降。人体关节序列若用于机器人，仍须单独重定向和检验接触及动力学。

## 结论

二代的核心是把参考数据和生成器表示对齐，而不是单纯减少推理步骤。选型时既看检索库覆盖与文本匹配，也要看样本多样性和动作物理可执行性。

## 关联页面

- [ReMoMask 第一代](./paper-remomask.md)
- [视觉聚焦与数据效率技术地图](../overview/visual-focus-data-efficiency-10-papers-technology-map.md)
- [扩散动作生成](../methods/diffusion-motion-generation.md)与[模仿学习](../methods/imitation-learning.md)
- [GenMo](../methods/genmo.md)与[HY-Motion-1](../methods/hy-motion-1.md)
- [运动重定向流水线](../concepts/motion-retargeting-pipeline.md)与[动作数据质量](../concepts/motion-data-quality.md)

## 参考来源

- [arXiv v1 全文归档](../../sources/papers/remomask_2_arxiv_2609_08365.md)
- [官方代码、权重与依赖边界](../../sources/repos/remomask-2.md)

## 推荐继续阅读

- [作者项目主页与演示](https://aigeeksgroup.github.io/ReMoMask-2/)

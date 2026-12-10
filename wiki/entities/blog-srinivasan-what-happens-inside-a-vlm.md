---
type: entity
project_id: srinivasan-what-happens-inside-a-vlm
project: https://srini-anirudh.github.io/blogs/what-happens-inside-a-vlm/
tags: [blog, vlm, interpretability, vision-language]
status: complete
updated: 2026-12-10
summary: "通过无图对照、线性探针和因果干预区别 VLM 内有视觉信息、能读出视觉信息和回答确实依赖图像；附 SmolVLM-256M 教学实验。"
original:
  - ../../sources/blogs/srinivasan_what_happens_inside_a_vlm.md
sources:
  - ../../sources/blogs/srinivasan_what_happens_inside_a_vlm.md
related:
  - ../concepts/mechanistic-interpretability.md
  - ./blog-srinivasan-from-vlms-to-vlas.md
  - ../methods/vla.md
  - ../methods/embodied-agent-benchmarking.md
---

# VLM 内部发生了什么：视觉语言模型的可解释性 | What Happens Inside a VLM

## 一句话定义

用无图对照、探针和内部干预检查：视觉线索有没有编码、是否穿过连接器、以及最终回答有没有依赖它。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| VLM | Vision-Language Model | 同时处理图像与语言的模型 |
| VQA | Visual Question Answering | 根据图像回答问题 |
| MG | Multimodal Gain | 带图与去图准确率的差 |
| SAE | Sparse Autoencoder | 将激活分解为稀疏特征的模型 |

## 为什么重要

看见红球并回答“红色”，与没看图却猜中，会拿到同一个分数。教程把测评从“答对没有”推进到“换掉这条证据，答案是否跟着改变”。这个思路可以迁移到 [具身智能体评测](../methods/embodied-agent-benchmarking.md)，但本文实验不是机器人验证。

## 核心原理

| 方法 | 能回答什么 | 不能直接推出什么 |
| --- | --- | --- |
| 真图、灰图、去图、最小反事实对 | 回答是否对可见证据和输入处理敏感 | 单一例子不变不等于模型一直不用图 |
| 编码器或连接器探针 | 某个属性能否从当前表征中读出 | 模型实际用上了该属性 |
| 注意力图、梯度、logit lens | 找到值得进一步检查的位置和层 | 热点就是因果路径 |
| 激活补丁、敲除、消融 | 在指定输入和干预设定下，该路径是否改变输出 | 单一模型的路径适用于其他架构 |

```mermaid
flowchart LR
    A["图像和任务文本"] --> B["视觉编码：探针检查是否可读"]
    B --> C["连接器：检查表征保留"]
    C --> D["语言模型：观察后再做受控干预"]
    D --> E["答案 logits"]
    A --> F["并行对照：灰图、去图、最小反事实"]
    F --> G["比较回答与概率是否随证据变化"]
    E --> G
```

## 源码运行时序图

核对 [e47ac6e 的配套 lab](https://github.com/srini-anirudh/blog-coding-tutorials/tree/e47ac6e1708faa57f665ef90cee7e1c413b3aebc/labs/what-happens-inside-a-vlm)。这里仅描绘 `05_patching.py`，与 `01_blind_baseline.py` 的对照评分是两条入口。

```mermaid
sequenceDiagram
    autonumber
    participant Script as 05_patching.py
    participant Scene as vlmscope.scenes
    participant VLM as vlmscope.model.VLM
    participant Hook as vlmscope.intervene
    participant Out as Report
    Script->>Scene: 渲染同一场景的原图与改色图
    Script->>VLM: 原图前向并捕获残差
    VLM->>Hook: 注册并记录前向激活
    VLM-->>Script: 原图目标答案概率与残差
    Script->>VLM: 改色图前向
    VLM-->>Script: 改色对照概率
    opt 原图与改色概率差达到脚本阈值
        Script->>VLM: 给改色前向传入指定层与位置的补丁
        VLM->>Hook: 注入原图激活
        VLM-->>Script: 读取末位置 logits
        Script->>Out: 聚合恢复率并保存结果
    end
```

## 工程实践

- **先测模型有没有用图。** 作者的 60 道颜色题，带图 86.7%、灰图 21.7%、去图 38.3%；应并列报告，不把任意一种遮蔽当作唯一无图基线。
- **有表征不等于答案用上了。** 在作者的两圆重叠实验，视觉编码器探针 100%，而 VLM 选答 47.5%。先确认匹配的评测输入和分割，再决定要换编码器还是查下游读取。
- **迁移到 [VLA](../methods/vla.md) 时另做闭环验收。** 可以先保持指令不变，构造只改变关键视觉线索的样本，再看动作是否适当地变化；动作能执行、对象真的被拿起是两个不同判据。

## 局限与风险

博客中的示意图不都是实测曲线；不同连接器、分辨率、位置编码与问题格式可能改变信息路径。SmolVLM 教学用的是合成图形和候选首 token 评分，并未复现所有引用论文。激活补丁只覆盖满足概率差门槛的样本，也不能用来证明实际部署中的因果机制或安全性。

## 关联页面

- [机制可解释性](../concepts/mechanistic-interpretability.md) · [同作者：从 VLM 到 VLA](./blog-srinivasan-from-vlms-to-vlas.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md) · [VLA](../methods/vla.md)

## 参考来源

- [作者文章、源码与结果核对归档](../../sources/blogs/srinivasan_what_happens_inside_a_vlm.md)

## 推荐继续阅读

- [What Happens Inside a VLM 作者原文](https://srini-anirudh.github.io/blogs/what-happens-inside-a-vlm/)
- [MMStar 原文：如何区分多模态增益与泄漏](https://arxiv.org/abs/2403.20330)

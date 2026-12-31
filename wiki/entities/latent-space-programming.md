---
type: entity
project_id: latent-space-programming
project: https://latent-space-programming.github.io/
tags: [world-models, latent-space, diffusion, agentic-robotics, generative-models]
status: complete
updated: 2026-12-31
summary: "CMU Latent Space Programming 让通用 LLM 生成程序，在冻结生成模型的推理轨迹中改写编码特征、去噪潜变量和注意力；视频一致性及部分仿真操作获益，完整论文及模型实现尚未开放。"
original:
  - ../../sources/sites/latent-space-programming.md
sources:
  - ../../sources/sites/latent-space-programming.md
  - ../../sources/repos/latent-space-programming-website.md
related:
  - ./weight-space-programming.md
  - ./paper-wisp-weight-space-programming.md
  - ./paper-manicycle.md
  - ../methods/generative-world-models.md
  - ../methods/diffusion-policy.md
---

# Latent Space Programming · 潜空间编程

> [作者技术博客](https://latent-space-programming.github.io/) · [Deepak Pathak 原帖](https://x.com/deepakpathak/status/2138320054005686614) · [官网仓库（仅网页）](https://github.com/latent-space-programming/latent-space-programming.github.io) · 完整论文待发布。

## 一句话定义

CMU 于 2026-12-29 发布 Latent Space Programming（LSP）技术博客：通用 LLM 编写程序对冻结生成模型中的推理期中间状态施加目标约束，运行后检查产物与修正程序，而非直接修改权重或重新训练网络。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| LSP | Latent Space Programming | 修改当前生成过程的中间表示 |
| WSP | Weight-Space Programming | 直接读取、构造或修改权重 |
| VAE | Variational Autoencoder | 编码和解码视觉潜变量 |
| DiT | Diffusion Transformer | 逐步去噪及注意力 |
| VLA | Vision-Language-Action | 输出机器人动作的多模态策略 |

## 为什么重要

LLM 擅长分析目标、逻辑和约束，生成网络擅长从数据学习的细节。如果用程序把二者连接，有机会在不更新权重的情况下改进模型输出。但中间状态并非具有统一语义、可直接互换的通用编程接口，模型架构与表示都限制可控性。

## 核心机制

```mermaid
flowchart LR
    A["任务目标、观测与约束"] --> B["LLM 编写潜状态程序"]
    B --> C["冻结模型：编码、注意力、逐步去噪"]
    C --> D["解码生成结果或动作"]
    D --> E["观察输出与约束检查"]
    E -->|修订程序| B
    E -->|达到验收目标| F["保留生成结果或程序"]
    W["原始预训练权重保持不变"] --> C
```

作者示例的技能族包括特征传输、局部去噪、注意力引导、潜变量细化、记忆、样本复用以及运动规划。长序列通过保存场景状态与复用历史潜变量维持一致性，并针对局部失败重新生成。

## 与 WSP、WISP 和 ManiCycle 的区别

| 工作 | 修改对象 | 何时动作 | 证据边界 |
| --- | --- | --- | --- |
| [Sparks of WSP](weight-space-programming.md) | 参数权重 θ，改变后可持久保存 | 开发或模型修补期 | 原始博客中玩具任务与语言模型对照，含反例 |
| [WISP](paper-wisp-weight-space-programming.md) | 小策略网络结构和权重 | 试验间生成；本地网络高频执行 | 真机 Allegro V5 和仿真特定任务 |
| [ManiCycle](paper-manicycle.md) | 取决于失效根因，可能编辑权重/采数据/修接口 | 研发试验闭环 | 不等于每次生成过程修改 latent |
| LSP | 冻结 θ，干预中间特征/去噪状态/注意力 | 推理生成过程中 | 作者博客仿真与视频等生成结果，未报告真机 |

WSP 是概念，不必然排斥梯度；MIT 博客的八组实验特意排除梯度训练以分离能力来源。LSP 代表另一个操作层，不能把本次潜变量干预叫成持续自我修改模型权重，也不要把生成视频的物理分数视作机器人可靠性。

## 评测与条件

| 官方评测 | 基线 | LSP |
| --- | ---: | ---: |
| Physics-IQ Verified 图生视频（MiniMax-H3） | 39.8% | Sol 61.1% / Astra 64.9% |
| Physics-IQ Verified 视频生视频 | 47.9% | 68.4% / 72.2% |
| World Models' Last Exam Physics | 54.9% | 70.2% / 70.5% |
| GR00T N1.6 仿真放杯关抽屉 | 22/400 (5.5%) | 57/400 (14.25%) |
| GR00T N1.6 仿真目标盘 | 32/200 (16%) | 54/200 (27%) |
| π0.5 LIBERO 仿真按顺序装两罐 | 0/44 | 44/44 |
| π0.5 LIBERO-90 仿真顶抽屉 | 1/44 | 32/44 |

物理视频模型采用最多五轮程序迭代、high reasoning，之前最佳比较使用 best-of-eight 选择，并不构成严格同计算预算比较。机器人 §6.4 为配对同初态评估；作者包装任务中 LSP 程序指定装入顺序和检查停止，基线收到文本顺序，额外信息不能忽略。配对边际计数不足以准确计算 McNemar，若无逐试次交叉表不能推断显著性。

其他模态：IVEBench 短/长分数 0.698/0.703→0.733/0.756；AudioTime timing F1 81.08→88.41%；虚拟染色核 mask mAP 0.611→0.707（同预算外部程序 0.676）。图像编辑整体 4.19 小于专用 I2I 编辑器 4.28，但 Action 4.42 高于 3.52。所有是作者报告，非本站复现。

## 工程实践

1. 对开发期候选程序保留冻结 checkpoint 哈希与相同随机种子；分开报告运行时推理预算、生成时间及人工/LLM 验证成本。
2. 设计保持条件（如不相关区域、约束、输出合法性），同时记录失败修补和独立留出复测。对仿真动作须运行真实物理仿真评价，不能仅评价生成动作视频。
3. 视频增广必须核对原动作和新视频的几何/接触一致性，并检验下游策略，不能因画面中运动合理就宣称完成实际操控。
4. **源码运行时序图：不适用。** 公开网页仓库只有展示资产和可视化代码；没有公开完整模型潜状态编程、动作控制接口或评测入口。上图依据博客说明，不是实际程序调用顺序。

## 局限

- 完整论文待发布：作者技术博客当前可读，代码、agent harness、完整评测数据及权重均未找到可用发布。后续论文/实现澄清后再更新。
- LLM 对合成图像和视频有漏检；局部修复、场景记忆不是正确性保证。不应把互动视频当可物理交互的数字孪生。
- 仿真操作只有四个公开场景的统计；未报告真机或稳定实时部署指标，额外模型推理和重复生成成本未完整披露。
- 生物结构相似度仅是构型匹配，不能代表物理稳定性；各模态结果是独立案例。

## 关联页面

- [Weight-Space Programming](weight-space-programming.md)：持久参数与瞬时潜变量干预的区别。
- [WISP](paper-wisp-weight-space-programming.md)：研发期写策略，本地网络执行。
- [ManiCycle](paper-manicycle.md)：按失败根因迭代数据与策略。
- [生成式世界模型](../methods/generative-world-models.md)：区分视频表现、可执行世界及物理评测。
- [Diffusion Policy](../methods/diffusion-policy.md)：去噪动作生成，与冻结表示干预对照。
- [WAM 纵深 Stage 1](../../roadmap/depth-wam.md)：世界侧预测与动作执行边界。

## 参考来源

- [作者技术博客与原帖归档](../../sources/sites/latent-space-programming.md)
- [官网仓库固定版本](../../sources/repos/latent-space-programming-website.md)
- [MIT 权重空间编程原文](https://rikiyat.github.io/blog/weight-space-programming/)

## 推荐继续阅读

[项目博客 §2、§3、§6.4 与 §7](https://latent-space-programming.github.io/)；先理解冻结权重与推理期可编辑表示，再核对评测及缺失公开实现。

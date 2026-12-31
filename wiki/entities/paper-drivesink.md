---
type: entity
project_id: drivesink
arxiv: "2612.05634"
status: complete
updated: 2026-12-31
tags: [paper, whu, ustc, hku, shanghai-ai-lab, driving, mllm, inference, token-compression]
summary: "DriveSink 在第4解码层将低分Token汇聚到BOS注意力汇流位置，同时独立按视角保留高价值多样Token；DriveMM在10%名义视觉Token保留率下STSBench42.43对42.53，NuInstruct预填充吞吐3.19倍，不是端到端安全或时延保证。"
original: ../../sources/papers/drivesink-arxiv-2612-05634.md
sources:
  - ../../sources/papers/drivesink-arxiv-2612-05634.md
related:
  - ./xeevision-1-9b.md
  - ../methods/ai-model-compression.md
  - ../methods/ai-model-serving-inference.md
  - ../methods/ai-benchmark-evaluation.md
  - ./paper-stsbench.md
---

# DriveSink：视觉 Token 压缩与注意力汇流补偿

## 一句话定义

冻结驾驶多模态大模型，把低分视觉 Token 的背景信息压入 BOS 表征，同时用独立的多样性选择保留显著视觉 Token，降低后续解码计算。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| BOS | Beginning of Sequence | 序列开头，作为注意力汇流载体 |
| MLLM | Multimodal Large Language Model | 多模态大语言模型 |
| GQA | Grouped Query Attention | 按KV头组关联查询头 |
| KV | Key-Value | 注意力键值缓存 |
| FFN | Feed-Forward Network | 前馈层 |
| FLOPs | Floating Point Operations | 浮点运算量 |

## 核心信息

| 项目 | 信息 |
|---|---|
| 作者 | Qianlong Yang、Xiaozhen Qiao、Ziheng Jiao、Yanlun Peng、Qian Zhou、Hongyuan Zhang、Xianda Guo |
| 机构 | 长城汽车、中国科学技术大学、武汉大学、香港大学、上海人工智能实验室 |
| 发表 | [arXiv:2612.05634v1](https://arxiv.org/abs/2612.05634)，2026-12-03；作者标注 AAAI 2027 接收 |
| 官方代码 | 论文标注 GitHub msls38/DriveSink；2026-12-30 API 与直接网页均返回404，暂无可核实实现、权重或许可 |

## 为什么重要

六路摄像头长视频会将视觉编码变成长序列。剪掉高冗余内容能提高吞吐，但被删 Token 可能包含危险源、遮挡和跨视角辅助证据。DriveSink 不是静态删相机，也不是训练新的驾驶策略，而是通过现有模型注意力模式补偿信息。BOS 在作者观测中跨层获得约20–40%注意力，不代表它天然包含场景几何。

## 核心原理与流程总览

```mermaid
flowchart LR
    A["多视角多帧 RGB"] --> B["视觉编码器和投影"]
    B --> C["第4解码层完整视觉序列"]
    T["文本和特殊 Token"] --> C
    C --> D["视角-帧 QK 与范数、视角原型评分"]
    D --> E["全局 Top-K 低分补集"]
    D --> F["每视角分数加权多样性选择"]
    E --> G["标准化分数与温度池化"]
    G --> H["BOS 范数缩放残差注入"]
    F --> I["后续解码层"]
    H --> I
    T --> I
    I --> J["驾驶问答与推理结果"]
```

- 对于每个相机-时间组，先平均查询向量（GQA 先按 KV 组汇聚），在组内对 QK softmax，再对头平均并乘视觉状态范数。视角事件相关性是隐藏向量与同相机跨帧均值原型的点积。两个非负评分相乘。
- 补偿支路用全局 Top ceil(Nr) 的**低分补集**；分数 z-score 后温度 softmax，加权平均得到摘要，单位化后以原 BOS 范数乘 λ=0.4 加回 BOS。
- 压缩支路从完整视觉集合重新出发，在每个视角内使用候选分数加权余弦距离的贪心最大最小选择。取 ceil(Nc r)，因此非空 C 路独立向上取整可令实际 kview 比全局 k 大至 C−1。两路只共享评分，池化集合不必是最终删除集合。
- 第4层之前仍处理完整视觉序列。文本及其他特殊 Token 不剪，后续层的注意力、FFN 和 KV 压力才降低；不能把“10% 视觉保留”当成 10% 全模型 FLOPs。

## 源码运行时序图

**不适用**：作者声明的官方仓库截至 2026-12-30 返回 404，无法核对可运行代码。上图是论文算法流程，不是假定源码调用栈。

## 实验评测与对比

四张 NVIDIA H20，DriveMM（SigLIP + Llama-3.1-8B），第4解码层进行剪枝与注入，比较方法各自官方层位，GPT-5.4 mini 评估 DriveLMM-o1；论文补充材料指出吞吐比与端到端时延不是等价指标。

| 视觉 Token 名义保留 | DriveLMM-o1 Overall | LingoJudge | NuInstruct Avg | STSBench Avg |
|---:|---:|---:|---:|---:|
| 100% Vanilla | 38.63 | 70.6 | 30.85 | 42.53 |
| 25% | 42.15 | 68.8 | 29.17 | 42.74 |
| 20% | 42.12 | 67.8 | 28.92 | 43.25 |
| 15% | 41.61 | 68.0 | 28.54 | 42.74 |
| 10% | 41.40 | 66.4 | 28.20 | 42.43 |

10% 保留时 STSBench 为基线的 99.765%（四舍五入99.8%），绝对下降0.10分；LingoQA 94.05%（94.1%）。NuInstruct Avg 是 (Accuracy+mAP+BLEU−MAE)/4 的组合口径，并非某个单任务成功率。即使 Overall 上升，DriveLMM-o1 Missing 字段25.14仍低于基线26.73。

| 10% 名义保留 | 预填充吞吐比 | 解码吞吐比 | FLOPs 比（基线/方法） | 总分 |
|---|---:|---:|---:|---:|
| NuInstruct 无Sink | 3.20× | 1.47× | 4.51× | 27.96 |
| NuInstruct DriveSink | 3.19× | 1.42× | 4.51× | 28.20 |
| STSBench 无Sink | 3.15× | 0.96× | 4.20× | 41.61 |
| STSBench DriveSink | 3.17× | 1.02× | 4.20× | 42.43 |

PACT 预填充5.92×/5.88×但分数低于 DriveSink。Sink 不是所有任务/保留率都获益（STSBench 25% 从43.36降42.74；NuInstruct 20% 从29.05降28.92）。补充材料显示 10% STSBench 最优第6层43.15，NuInstruct 第10层28.92；BOS+1 在 NuInstruct 优于 BOS，说明默认λ与注入位置并非普适。100% 保留另用25% Top-K 定义池化集合，STSBench42.53→42.95，LingoQA70.6→71.8，未证明因果机制。

## 工程实践与局限

- 原论文及补充已核读；代码链接404，未取得实现、模型发布资产、许可证、实际 GPU 复现。作者未报告每回合绝对毫秒时延、嵌入式运行或闭环驾驶安全。
- 固定输入序列、同一模型与同一任务协议下分别验收 prefill、decode、TTFT、p99端到端耗时和长尾漏检；不同剪枝层不宜简单横比 FLOPs。
- 验证实际保留率及视角采样、早期层冗余，检查 BOS 原表示扰动和分数范数偏置。温度 τ 的具体数值未明确报告，源码未能补核。
- STSBench 是离线时空选择题，99.8% 基线保留并不是99.8%正确率，更不是控制安全性。

## 结论

DriveSink 用共享评分分离显著多样性选择和低分视觉上下文补偿，适合研究驾驶 MLLM 的推理阶段压缩。

- 验收同测试协议的分数与吞吐，而非夸大为控制频率。
- 记录名义和真实 Token 数以及未压缩前几层的耗时。
- 针对任务选择剪枝层、注入强度与位置；逐项看损失。
- 未取得正式可运行代码之前，不把论文宣称当作独立复现。

## 关联页面

- [XeeVision-1-9B](./xeevision-1-9b.md) — 对照编码前预算分配与解码层压缩；不可直接比较 TTFT 与机器人闭环时延。

- [AI 模型压缩](../methods/ai-model-compression.md)
- [AI 模型推理与服务](../methods/ai-model-serving-inference.md)
- [AI 基准评测](../methods/ai-benchmark-evaluation.md)
- [STSBench](./paper-stsbench.md)
- [模型架构纵深](../../roadmap/depth-model-architecture.md)

## 参考来源

- [DriveSink 论文全文与附录核读](../../sources/papers/drivesink-arxiv-2612-05634.md)

## 推荐继续阅读

- [arXiv 全文](https://arxiv.org/pdf/2612.05634v1)
- [DriveMM 原始论文](https://arxiv.org/abs/2412.07689)
- [NuInstruct 原始论文](https://arxiv.org/abs/2401.00988)

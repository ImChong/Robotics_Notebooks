---
type: entity
project_id: tracer-causal-world-model-quantization
arxiv: "2612.35525"
project: "https://robbyant-research.github.io/TRACER/"
code: "https://github.com/robbyant-research/TRACER"
tags: [paper, world-model, quantization, low-rank, inference]
status: complete
updated: 2026-12-29
summary: "TRACER 利用未来chunk对历史K/V投影误差的局部敏感度加权低秩修正，降低量化因果视频生成的时序退化。"
original:
  - ../../sources/papers/tracer-arxiv-2612-35525.md
sources:
  - ../../sources/papers/tracer-arxiv-2612-35525.md
  - ../../sources/repos/tracer.md
  - ../../sources/sites/tracer.md
  - ../../sources/models/tracer.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/generative-world-models.md
  - ./hy-worldplay-1-5.md
  - ./lingbot-world.md
---

# TRACER：因果世界模型的时序响应感知量化校准

[论文](https://arxiv.org/abs/2612.35525) · [项目页](https://robbyant-research.github.io/TRACER/) · [源码](https://github.com/robbyant-research/TRACER) · [修正与量化权重](https://huggingface.co/Robbyant-Research/TRACER)

## 一句话定义

离线识别历史K/V中更影响未来生成的误差方向，给冻结低比特投影配少量低秩修正，而非量化KV缓存本身。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| DiT | Diffusion Transformer | 扩散Transformer |
| KV | Key-Value Cache | 历史键值缓存 |
| PTQ | Post-Training Quantization | 训练后量化 |
| SVD | Singular Value Decomposition | 奇异值分解 |
| RoPE | Rotary Positional Embedding | 旋转位置编码 |
| VAE | Variational Autoencoder | 变分自编码器 |

## 为什么重要

自回归视频的历史键值会被后续chunk反复读取，量化误差可以累积为几何扭曲与纹理退化。仅局部还原投影误差不能区分后续影响。

## 核心原理

1. 量化模型生成校准轨迹、收集K/V输入和后续注意读取；固定query计算value权重平方和，key再乘query通道平方和value残差。RoPE成对平均，剪裁及均匀先验混合ρ=.25，得到对角D。
2. 同一输入的全精度/冻结量化投影输出作ridge残差拟合，Gram矩阵 Cholesky L，使用 rank32截断SVD压缩DΔWL；离线解决局部加权低秩问题。
3. 16条轨迹、2轮量化自生成重新采样，每轮替换而非叠加修正，推理只保留静态α/r低秩分支；SVDQuant可替换已有分支。缓存仍BF16全历史。

## 流程总览

```mermaid
flowchart TD
 Q["冻结量化模型滚动生成"] --> X["采集投影输入与历史注意读取"]
 X --> R["全精度局部投影残差"]
 X --> D["因果敏感度加权 D"]
 R --> S["ridge 与加权 rank32 SVD"]
 D --> S
 S --> A["替换 K/V 低秩修正"]
 A --> Q
 A --> I["离线校准完成后在线推理"]
```

## 实验结果与基线对比

| 条件 | 作者报告 |
|---|---|
| 两主模型W3A8 | imaging +2.43，尾3秒 +3.22 |
| W4A8 | imaging +0.81，尾+1.12 |
| 4卡14B CPU T5 | 32.42→26.89s；43.09→17.68GiB峰值 |
| 4卡14B GPU T5异步 | 22.47s（相对BF16快30.7%），rank0 28.27GiB |
| 单卡14B | BF16 OOM；修正69.20s/41.56GiB |
| 相同量化基线开销 | 最多2.95% latency、0.05GiB额外峰值 |

RTX5880 Ada 48GiB、约5秒素材16fps、5预热5计时中位数，不含模型加载/MP4写盘，不能推导消费卡实时速度；不同文本编码器放置下的最大节省不可合并为单个配置。质量测试各10–15秒视频。

## 工程实践与代码执行时序

```mermaid
sequenceDiagram
 participant B as benchmark.py
 participant R as Native runner
 participant Q as Frozen quant model
 participant T as TracerLinear
 B->>R: resolve preset and pair
 R->>Q: load quant weights
 R->>T: load matching correction
 loop Causal chunk
 Q->>T: K/V input
 T-->>Q: quant output + low rank residual
 Q->>Q: denoise and refresh BF16 cache
 end
 Q-->>R: video latents
 R-->>B: decoded clip and measured metrics
```

源码仅提供已拟合推理，缺完整校准实现。支持GPTQ/TurboBoA；SVDQuant/DVD-Quant仅论文结果。固定HF公开20对文件约54.23GB，另下载上游模型；必须匹配位宽和基座版本。下载和benchmark dry-run通过，仅证明参数解析，不代表模型运行。

## 局限与风险

固定query对角敏感度忽略全链路传播，严重失真时小rank不能恢复。WBench代理视觉与导航评分不是真机成功率。SVD闭式最优仅对固定数据和度量成立。完整历史缓存增长、VAE和文本计算仍可能主导时延；8GB显卡无部署验证。源码Apache-2.0，HY上游协议与LingBot非商用许可独立。

## 结论

正确量化目标应考虑历史误差如何影响后续生成；测速度同时分离峰值显存、常驻权重、首chunk、整段吞吐与视频质量。

## 关联页面

- [推理与模型服务](../methods/ai-model-serving-inference.md)
- [生成式世界模型](../methods/generative-world-models.md)
- [HY-WorldPlay1.5](hy-worldplay-1-5.md)
- [LingBot-World](lingbot-world.md)

## 参考来源

- [原文与附录](../../sources/papers/tracer-arxiv-2612-35525.md)
- [推理实现](../../sources/repos/tracer.md)
- [项目](../../sources/sites/tracer.md)
- [权重](../../sources/models/tracer.md)

## 推荐继续阅读

- [附录 C、I、J：数学目标与性能口径](https://arxiv.org/html/2612.35525v2)

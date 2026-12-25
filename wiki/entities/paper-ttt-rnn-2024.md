---
type: entity
project_id: ttt-rnn-2024
tags: [paper, stanford, ucsd, berkeley, meta, rnn, test-time-training]
status: complete
updated: 2026-12-25
venue: "arXiv 2024；ICML 2025（PMLR 267, 57503–57522）"
arxiv: "2407.04620"
code: "https://github.com/test-time-training/ttt-lm-pytorch"
summary: "TTT 以固定尺寸可学习模型权重作为序列层隐状态，用测试 token 自监督更新快权重，再输出当前 token 的表征。"
related:
  - ../concepts/agent-memory-and-dreaming.md
  - ../concepts/robot-in-context-learning.md
  - ./paper-complementary-learning-systems-1995.md
  - ./paper-vgg-ttt.md
  - ../methods/robot-policy-learning.md
  - ../methods/generative-world-models.md
sources:
  - ../../sources/papers/ttt-rnn-2024.md
  - ../../sources/repos/ttt-rnn.md
original:
  - ../../sources/papers/ttt-rnn-2024.md
---

# Learning to (Learn at Test Time): RNNs with Expressive Hidden States（TTT，2024/2025）

## 一句话定义

TTT 以固定尺寸可学习模型权重作为序列层隐状态，用测试 token 自监督更新快权重，再输出当前 token 的表征。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| TTT | Test-Time Training | 测试序列内自监督优化快权重 |
| RNN | Recurrent Neural Network | 固定大小状态的递归序列模型 |
| MLP | Multi-Layer Perceptron | TTT-MLP 的隐状态模型 |
| KV | Key-Value | 注意力显式历史缓存对照 |
| PPL | Perplexity | 语言下一 token 预测指标 |

## 为什么重要

机器人长历史需要状态压缩；传统 RNN 固定状态可能丢信息，注意力缓存随时间扩展，TTT 提出明确优化内循环目标的另一种结构。

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Yu Sun、Xinhao Li、Karan Dalal、Jiarui Xu、Arjun Vikram、Genghan Zhang、Yann Dubois、Xinlei Chen、Xiaolong Wang、Sanmi Koyejo、Tatsunori Hashimoto、Carlos Guestrin |
| 机构 | 斯坦福大学、加州大学圣地亚哥分校、加州大学伯克利分校、Meta AI |
| 发表 | arXiv 2024；ICML 2025（PMLR 267, 57503–57522） |
| 原文 | [正式入口](https://arxiv.org/abs/2407.04620) · [可读全文](https://arxiv.org/pdf/2407.04620v4) |

## 核心机制

- 外循环以下一 token 预测训练 $\theta_K,\theta_V,\theta_Q,\theta_{init},\theta_{lr}$ 等；内循环将 token 映射为训练、标签、测试视图。
- $\ell(W;x_t)=||f(\theta_Kx_t;W)-\theta_Vx_t||^2$，$W_t=W_{t-1}-\eta \nabla_W\ell$；输出 $z_t=f(\theta_Qx_t;W_t)$。每条序列从共享初始快权重出发。
- TTT-Linear 内模型为矩阵；TTT-MLP 两层且隐藏维度为输入四倍，均采用 LN 和残差；学习率可按 token 门控。
- mini-batch TTT 在当前块共同参考权重上算梯度，再用因果掩码获取块内前缀更新。dual form 用矩阵乘避免显式保存每个中间权重，和对应 primal 计算等价，不等同纯逐 token 在线 GD。

### 流程总览

```mermaid
flowchart LR
  X["输入 token"] --> K["训练和标签视图 K 和 V"]
  K --> L["自监督重建损失"]
  W["本序列快权重"] --> L
  L --> G["块内因果梯度更新"]
  G --> W
  X --> Q["测试视图 Q"]
  Q --> O["更新后模型输出"]
  W --> O
  O --> P["语言预测外循环"]
  P -.-> K
```

## 实验与评测结果

表1 125M ablation：原始线性注意力 PPL15.91，改进后15.23，等价TTT15.23；可学习初值15.27、LN+残差14.05、mini-batch16 降至12.35、可学习步长11.99、Mamba骨干11.09。最大单项减量来自块梯度16（−1.70）。

125M、350M、760M、1.3B；Pile 2k/8k、Books3 1–32k。Pile2k 的 TTT-Linear 与 Mamba/Transformer 接近；8k TTT 优于 Mamba；Books32k TTT-Linear/MLP 优于 Mamba。长上下文 TTT-MLP PPL/FLOPs 潜力较大但 wall-clock 较沉重；作者2k TPU v5e-256 训练迭代 TTT-Linear 0.27s vs Transformer0.30s；dual form 在 JAX/TPU 对 primal 超5倍是内部实现速度。图12 NVIDIA A100 80GB PCIe prefill batch16、decode batch512。均非机器人推理时延。

## 与其他工作对比

普通 attention 保存全部 KV，单步代价随长度增长；普通 RNN 与 TTT 压缩为固定状态。在线步长1且去掉 LN/残差的 Linear TTT 与 DeltaNet 等价；批量梯度/指定初始化条件下与线性注意力对应，不等同任意 self-attention。定理1 特例须线性 f、batch GD、W0=0、η=1/2；定理2 的非参数 Nadaraya–Watson 与 softmax attention 等价，但这时历史显式存储、并没有固定内存优势。CLS 是神经记忆理论，TTT 是可微网络设计。

## 源码运行时序图

官方 PyTorch README 的模型调用和 ttt.py 核心类，静态源码核对：

```mermaid
sequenceDiagram
  autonumber
  participant U as 调用者
  participant L as TTTForCausalLM.forward
  participant M as TTTModel.forward
  participant B as Block / TTTBase.forward
  participant T as TTTLinear.ttt
  participant C as TTTCache
  U->>L: input_ids
  L->>M: input_ids 与 cache_params
  M->>C: 首次推理初始化各层快权重
  M->>B: embeddings 和 cache
  B->>B: QKV 投影、RoPE
  B->>T: get_ttt_inputs 后按块传入
  alt 完整块或无 cache
    T->>T: scan compute_mini_batch dual
  else 增量解码
    T->>T: primal 累积本块梯度
  end
  T->>C: update 权重或部分梯度
  T-->>B: TTT 输出 hidden states
  B-->>M: 归一化、投影
  M-->>L: final hidden states 和 cache
  L-->>U: lm_head logits
```

仅覆盖官方教学实现，并非 GPU kernel 实测。官方 JAX 训练入口 python3 -m ttt.train，125M 配置 2048×256 tokens、4800 steps；train_step 以 model.apply 前向、外部 token CE 和 jax.value_and_grad 优化；ttt_layer.py 的 vmap + scan 分组执行，块内 jax.vjp 与三角掩码更新内部快权重。

## 工程实践

具身迁移需设计观察/动力学自监督信号、episode 隔离、reset、异常回退；固定策略频率和输入输出接口，测成功率、遗忘、P99时延及显存。语言模型权重不能直接接执行器。

## 局限与风险

官方 PyTorch repo 可用但教学实现不推荐训练；JAX 训练和 GPU kernels 另有仓库。README 模型构造是随机初始化，没有证明预训练权重效果；tokenizer、数据许可证与权重获取另核。未实际运行训练或推理，ICML PMLR 正式PDF未成功下载，作者 arXiv v4 33页已逐章通读。

## 结论

**固定内存并不代表低延迟，真正需验证的是快权重目标与硬件代价。**

1. 区分内外循环参数和序列重置。
2. 比较 PPL/FLOPs 及实际 prefill/decode 时延。
3. 具身迁移需另设计反馈和测试。

## 关联页面

- [Agent 记忆与巩固](../concepts/agent-memory-and-dreaming.md)
- [机器人上下文学习](../concepts/robot-in-context-learning.md)
- [互补学习系统](./paper-complementary-learning-systems-1995.md)
- [VGG-T³ 几何 TTT](./paper-vgg-ttt.md)

- [机器人策略学习：测试时更新与闭环验收](../methods/robot-policy-learning.md)
- [生成式世界模型：比较序列预测与状态更新，不混同目标函数](../methods/generative-world-models.md)

## 参考来源

- [原始资料归档](../../sources/papers/ttt-rnn-2024.md)
- [原始资料归档](../../sources/repos/ttt-rnn.md)

## 推荐继续阅读

- [正式论文入口](https://arxiv.org/abs/2407.04620)
- [ICML 2025 正式论文记录](https://proceedings.mlr.press/v267/sun25h.html)
- [JAX 训练代码](https://github.com/test-time-training/ttt-lm-jax)
- [推理 kernels](https://github.com/test-time-training/ttt-lm-kernels)

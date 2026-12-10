# Running VLAs at Real-time Speed（arXiv:2510.26742）

> 来源归档（paper）

- **标题：** Running VLAs at Real-time Speed
- **类型：** paper
- **作者：** Yunchao Ma, Yizhuang Zhou, Yunhuan Yang, Tiancai Wang, Haoqiang Fan（Dexmal、StepFun）
- **arXiv：** <https://arxiv.org/abs/2510.26742>（v1，2025-10-30）
- **PDF：** <https://arxiv.org/pdf/2510.26742>
- **代码：** <https://github.com/Dexmal/realtime-vla>
- **核对范围：** 通读 arXiv:2510.26742v1 PDF §1–7、Table 1–3、Fig. 1–2 与真机接下落马克笔实验说明。
- **通读：** 已完成

## 核心摘录

- 在单张 RTX 4090（BF16、空文本 prompt、`chunk=63`、10 步流匹配）上，通过 CUDA Graph（106.5 → 43.5 ms）、计算图折叠（RMSNorm 吸收、10 步时间偏置查表、QKV 合并、17 层截断 → 35.7 ms）与 Triton 算子融合/Partial Split-k，将 $\pi_0$ 双视角推理压至 **27.3 ms**（36.6 FPS，单视角 20.0 ms，三视角 36.8 ms）。
- 利用 VLM 计算受限与 Action Expert（300M）带宽受限的互补性实现双流并发（VLM + 10 AE = 26.3 ms；VLM + 16 AE = 32.7 ms），并提出 480 Hz 力控 / 30 Hz 视觉 / <1 Hz 文本三闭环全流式架构（第 6 节尚为概念验证蓝图）。
- 30 FPS 低延迟 USB 相机配上下双夹爪实测接下落马克笔 10/10 成功，端到端反应 <200 ms。

## 对 wiki 的映射

- [`wiki/entities/paper-agentic-2510-26742.md`](../../wiki/entities/paper-agentic-2510-26742.md)

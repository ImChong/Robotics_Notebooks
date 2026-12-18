# Denoising Diffusion Probabilistic Models

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/2006.11239) · [arXiv 摘要](https://arxiv.org/abs/2006.11239)
- **核对范围：** 下载并核对作者 PDF（25 页，v2）标题、方法与本文引用的评测口径；尚未完成逐节、全部实验与附录复读。
- **通读：** 未完成
- **版本指纹：** SHA-256 `aee5e07a802e8dfd2a386374c94fd61d1d056cb7e1e0fec4f28e8120ff5d8505`。
- **作者仓入口：** [diffusion 固定提交](https://github.com/hojonathanho/diffusion/tree/1e0dceb3b3495bbe19116a5e1b3596cd0706c543)。已核其公开 HEAD 与 README；未核全量源码或权重，本轮不画运行调用时序。

## 核心摘录（归纳）

1. 方法：固定前向加噪和可学习的反向过程；噪声预测的简化训练损失与变分推导有关，训练单时间步不等于采样一步。
2. 指标与条件：图像生成质量来自论文图像实验；机器人 Diffusion Policy 需另外加入观测条件及动作块执行。
3. 使用边界：采样步数和调度器会影响时延；不要以图像 FID 代替机器人的任务成功。

对 wiki 的映射：[DDPM：去噪扩散概率模型](../../wiki/entities/paper-ddpm.md)。

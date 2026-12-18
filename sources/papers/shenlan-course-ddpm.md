# Denoising Diffusion Probabilistic Models

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/2006.11239) · [arXiv 摘要](https://arxiv.org/abs/2006.11239)
- **核对范围：** arXiv v2 全文，正文 §§1–6 和附录 A–D；核对算法 1–4、目标推导、架构、CIFAR10 消融与结果。
- **通读：** 已完成
- **版本指纹：** SHA-256 `aee5e07a802e8dfd2a386374c94fd61d1d056cb7e1e0fec4f28e8120ff5d8505`。
- **作者仓入口：** [diffusion 固定提交](https://github.com/hojonathanho/diffusion/tree/1e0dceb3b3495bbe19116a5e1b3596cd0706c543)。已核其公开 HEAD 与 README；未核全量源码或权重，本轮不画运行调用时序。

## 核心摘录（归纳）

1. 方法：固定前向加噪和可学习的反向过程；噪声预测的简化训练损失与变分推导有关，训练单时间步不等于采样一步。
2. 指标与条件：图像生成质量来自论文图像实验；机器人 Diffusion Policy 需另外加入观测条件及动作块执行。
3. 使用边界：采样步数和调度器会影响时延；不要以图像 FID 代替机器人的任务成功。

对 wiki 的映射：[DDPM：去噪扩散概率模型](../../wiki/entities/paper-ddpm.md)。

## 全文复核

训练随机选一个时间步并闭式加噪，采样原设置从高斯做 1,000 步反向去噪；简化噪声目标去掉 ELBO 的随时间权重。CIFAR10 训练参考集 FID 3.17 和测试参考集 5.24 不应混用。

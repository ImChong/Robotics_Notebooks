# Learning to (Learn at Test Time): RNNs with Expressive Hidden States（TTT，2024/2025）

- **类型：** 原始论文
- **作者：** Yu Sun、Xinhao Li、Karan Dalal、Jiarui Xu、Arjun Vikram、Genghan Zhang、Yann Dubois、Xinlei Chen、Xiaolong Wang、Sanmi Koyejo、Tatsunori Hashimoto、Carlos Guestrin
- **机构：** 斯坦福大学、加州大学圣地亚哥分校、加州大学伯克利分校、Meta AI
- **发表：** arXiv 2024；ICML 2025（PMLR 267, 57503–57522）
- **链接：** <https://arxiv.org/abs/2407.04620>
- **全文：** <https://arxiv.org/pdf/2407.04620v4>
- **核对日期：** 2026-12-25
- **通读：** 已完成
- **核对范围：** arXiv v4（2025-08-31）33页，正文 §1–5、图1–12、表1–2、作者贡献和参考文献；Appendix A–C 的推导及实验设置、图13–16 与表3。ICML 2025 正式元数据已核对，正式PDF下载503/备用路径404，故以作者arXiv v4为主要文本。PyTorch README/ttt.py核心类、JAX README、125M训练脚本、train.py 与 model.py / ttt_layer.py 已核对。
- **知识节点：** [详情](../../wiki/entities/paper-ttt-rnn-2024.md)

## 资料定位

TTT 以固定尺寸可学习模型权重作为序列层隐状态，用测试 token 自监督更新快权重，再输出当前 token 的表征。

- [ICML 2025 正式论文记录](https://proceedings.mlr.press/v267/sun25h.html)
- [JAX 训练代码](https://github.com/test-time-training/ttt-lm-jax)
- [推理 kernels](https://github.com/test-time-training/ttt-lm-kernels)

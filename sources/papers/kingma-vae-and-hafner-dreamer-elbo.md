# ELBO：AEVB 与 Dreamer v1

- **一手原文：** [Kingma & Welling, Auto-Encoding Variational Bayes, 1312.6114v11](https://arxiv.org/pdf/1312.6114v11)；[Hafner et al., Dream to Control, 1912.01603v3](https://arxiv.org/pdf/1912.01603v3)。
- **通读：** 已完成
- **核对范围：** AEVB §2.1–2.4 和 Gaussian KL 附录；Dreamer §3 算法 1、§5.1 及附录有关优化超参数；只计本页讨论的 ELBO、RSSM 和训练损失相关段落。两 PDF SHA-256 分别为 bdcb63b79ed88f64f8ee2d43a721930d01dde5441a4dba20ecaa2342b34e017c、318891d59ba0065f57eb0e735735700e5eb528f53bf08b81c773437385586c64。
- **对应源码：** [Dreamer 56d4d444，dreamer.py](https://github.com/danijar/dreamer/blob/56d4d444dfd0582b0e79dab80aebbea74c0ce40d/dreamer.py#L154-L184)。_train 中先计算 post/prior，再使用预测头的似然和均值 KL，模型训练与想象策略更新是不同路径。未运行。

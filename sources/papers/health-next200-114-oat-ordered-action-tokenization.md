# OAT：有序动作 Tokenization（Ordered Action Tokenization）：固定原文核对

- **固定原文：** <https://arxiv.org/pdf/2602.04215v1>（arXiv:2602.04215v1）
- **核对范围：** 作者全文中的方法、评测协议、实验表、局限及附录（可得时）
- **通读：** 已完成

图 5 在 LIBERO 分别改变执行的动作数量与解码的有序 token 数；表 III 打乱排序后表现下降。

做端侧实验时独立扫描执行动作窗口和解码 token 数，单列推理负载。

表 II 以一张 A100 上的单次策略推理计时，不是控制总延迟。

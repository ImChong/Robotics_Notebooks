# 输入预条件与在线回归的原始来源

- **一手原文：** [Newton–Muon v1](https://arxiv.org/html/2604.01472v1) · [Activation-Keyed Momentum v3](https://arxiv.org/html/2608.19491v3)。
- **通读：** 已完成
- **核对范围：** Newton–Muon §2 的矩阵符号和 Corollary 1、§§3–6 及附录的实验和曲率假设；AK-Momentum §3 的归一化 key、Theorem 3.4 界以及实验、部署伪代码与附录。旧版被引用为 DeltaMomentum，现版名称与研究结论使用 v3。博客解读仅作历史谱系，不作为本条实验的证据。
- **源码入口：** [Newton–Muon 脚本 1](https://github.com/zhehangdu/Newton-Muon/blob/df78af0db523d8bceb25af4919a3e3e7082b80f3/train_gpt_newton_muon_1.py) 的 Muon.step 与刷新路径；[AK-SGD](https://github.com/euijinh/AK-Momentum/blob/6cd8dfcee64f8298ed5eeb58460d02f68a984591/ak_momentum/ak_sgd.py) 的 ak_momentum_update、step 与 [activation capture](https://github.com/euijinh/AK-Momentum/blob/6cd8dfcee64f8298ed5eeb58460d02f68a984591/ak_momentum/capture.py)。
- **边界：** 脚本 1 在动量前预条件梯度；不能假定与“先求梯度 EMA 再按当前统计预条件”在时间变换下可交换。AK-SGD 中未捕获的一维或其他参数回退 EMA。未执行代码、LLM 或机器人策略训练。

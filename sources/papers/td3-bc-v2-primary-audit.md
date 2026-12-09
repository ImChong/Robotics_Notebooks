# A Minimalist Approach to Offline Reinforcement Learning（TD3+BC）

- **类型：** 论文原文与作者实现
- **原文：** <https://arxiv.org/html/2106.06860v2> · [PDF](https://arxiv.org/pdf/2106.06860v2)
- **通读：** 已完成
- **核对范围：** 正文 §§1–7、附录 A–C，重点核对 §§4–6、公式 (3)–(5)、表 2 及附录 C.3；交叉检查作者实现 `main.py` 和 `TD3_BC.py`。

## 原文核对

Scott Fujimoto、Shixiang Shane Gu，NeurIPS 2021。论文将离线设定定义为训练只消费固定批数据。普通 TD3 在缺少在线纠正时可能放大分布外动作的估值误差；TD3+BC 保留 TD3 的 critic 目标，在 actor 目标中加动作模仿均方误差，并用数据集统计量归一化状态。Table 2 的 D4RL MuJoCo 结果使用 v0 数据，C.3 的 Decision Transformer 对照重新在 v2 数据运行；不能横跨版本直接比较。同用 v0 时，Hopper-medium 上 TD3+BC 为 99.5 ± 1.0，BC 为 30.0 ± 0.5；HalfCheetah-random 为 10.2 ± 1.3 对 2.0 ± 0.1，明显低于同表的 TD3+BC Medium/Expert 得分。这里是归一化回报，不是真机成功率。

作者实现：[训练入口](https://github.com/sfujim/TD3_BC/blob/main/main.py)一次性将 D4RL 数据转入回放缓冲区；定期调用另一个环境作评估，返回的是评分，不写入训练缓冲区。[更新实现](https://github.com/sfujim/TD3_BC/blob/main/TD3_BC.py)每批更新双 critic，按间隔更新 actor 和目标网络。公式 (5) 描述对数据状态动作对上的绝对 Q 求平均；代码则以当前 actor 动作对应的绝对 Q 的 minibatch 均值停止梯度后做比例缩放。比例细节以所复现实验锁定的实现为准。本次只核对原文与源码，未重跑基准。

对应[比较页](../../wiki/comparisons/online-vs-offline-rl.md)。

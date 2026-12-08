# Addressing Function Approximation Error in Actor-Critic Methods

- **类型：** 论文原文
- **原文：** <https://arxiv.org/pdf/1802.09477v3>
- **通读：** 已完成
- **核对范围：** 正文 §§1–7、Algorithm 1、表 1–2 及补充材料的训练与消融配置。

## 原文核对

Fujimoto、van Hoof、Meger；ICML 2018。TD3 用同一目标动作上的两个目标 critic 最小值构造 bootstrap 目标；延迟更新 actor 和目标网络；对 target actor 输出加入截断噪声进行目标策略平滑。实现使用目标噪声标准差 0.2、截断 0.5、更新间隔 d=2、Polyak τ=0.005；目标平滑噪声与收集数据用的探索噪声分开。比较面向 MuJoCo 连续控制，非真机结果。

对应[知识页](../../wiki/methods/td3.md)。

# Information-Theoretic Model Predictive Control: Theory and Applications to Autonomous Driving（IEEE T-RO 2018 / MPPI）

> 论文来源归档（ingest）

- **标题：** Information-Theoretic Model Predictive Control: Theory and Applications to Autonomous Driving
- **缩写：** IT-MPC / MPPI（Model Predictive Path Integral）
- **类型：** paper / mppi / sampling-mpc / autorally / autonomous-drifting
- **作者：** Grady Williams、Paul Drews、Brian Goldfain、James M. Rehg、Evangelos A. Theodorou
- **机构：** 佐治亚理工学院（Georgia Tech AutoRally）
- **期刊：** *IEEE Transactions on Robotics (T-RO)*，Vol. 34, No. 6, pp. 1603–1622，2018（arXiv:1707.02342v1）
- **arXiv：** <https://arxiv.org/abs/1707.02342>
- **PDF：** <https://arxiv.org/pdf/1707.02342v1>
- **代码：** 与 AutoRally 开源生态关联（<https://github.com/AutoRally/autorally>）。
- **核对范围：** 核心推导与实车实验通读（§I–§V 自由能下界/KL 最小化/重要性采样更新律/Savitzky-Golay 滤波，及 §VII AutoRally 实车 1700+ 圈松散泥地极速与稳定大侧滑测试；§VI 随机最优控制等价证明详略参考摘要）
- **通读：** 已完成
- **入库日期：** 2026-11-30
- **一句话说明：** 通过自由能极小化与 KL 散度重要度采样推导无导数采样式最优控制律 **MPPI**，借助 GPU 并行前向展开在 Georgia Tech 1:5 AutoRally 越野赛车（>1700 圈 / >100 km）上实现 40 Hz 实时大侧滑过弯与极限防翻稳态控制。

---

## 核心摘录（来自论文全文）

### 1. 信息论自由能下界与 GPU 并行采样式控制律（§II–§V）

- **目标：** 不借助线性化或梯度的情况下，对一般非线性离散/随机动力学（含非光滑代价函数如撞墙惩罚与指示函数）最小化有限时域自由能目标。
- **信息论推导：** 利用 Jensen 不等式建立自由能上界，等价于最小化受控轨道分布与最优 Boltzmann 轨道分布之间的 KL 散度；由此直接得到无须值函数网格化、仅基于上千条 Monte-Carlo GPU 采样轨迹按指数权重 \(\exp(-S/\lambda)\) 加权平均的更新公式。
- **控制平滑（Savitzky-Golay）：** 对采样后更新的控制序列施加局部多项式滤波（Savitzky-Golay filter），抑制高频随机采样抖振以保护真实舵机与电调。

### 2. 神经网络辨识模型 vs 解析基函数模型 & AutoRally 泥地极限实测（§VII）

- **测试平台：** 1:5 AutoRally 电动/油动混合改装车（~22 kg），在松散非铺装泥沙环形赛道累积测试 **>1700 圈、总里程 >100 km**。
- **动力学模型对比：** 比较手工设计的 25 维物理基函数线性回归模型与 **2 层 × 32 神经元（tanh）神经网络**前向模型——两者均可实时驱动 **40 Hz、2.0 s 前向预测时域**，而轻量神经网络在抓地—松散泥土强非线性跃变区域明显降低轨迹偏差。
- **自主可控“带侧滑入弯（Sliding into turns）”与防甩尾稳定代价：** 在状态代价中引入横摆/侧倾抑制与防侧滑失控护栏（含滚转稳定角约束 \(|\zeta| \le 0.75\,\text{rad} \approx 42^\circ\)），使策略在松散泥地入弯时主动提前反打方向、大角度滑移并保持稳定高速出弯。

## 对 wiki 的映射

- 方法页：[MPPI（Model Predictive Path Integral）](../../wiki/methods/mppi.md)
- 概念页：[自主漂移控制](../../wiki/concepts/autonomous-drifting-control.md)
- 对比页：[抓地竞速 vs 漂移控制](../../wiki/comparisons/grip-racing-vs-drifting-control.md)
- 纵深路线：[AI 竞速赛车纵深路线](../../roadmap/depth-car-racing.md) Stage 4

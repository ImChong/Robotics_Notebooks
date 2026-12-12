# Momentum Control with Hierarchical Inverse Dynamics on a Torque-Controlled Humanoid（Herzog et al., 2016）

> 来源归档（ingest · 原文通读）

- **标题：** Momentum Control with Hierarchical Inverse Dynamics on a Torque-Controlled Humanoid
- **作者：** Alexander Herzog、Nicholas Rotella、Sean Mason、Felix Grimminger、Stefan Schaal、Ludovic Righetti
- **Venue：** Autonomous Robots（Springer, 2016）
- **arXiv：** <https://arxiv.org/abs/1410.7284v2>
- **PDF：** <https://arxiv.org/pdf/1410.7284v2>
- **正式出版及机构书目：** <https://doi.org/10.1007/s10514-015-9476-6> · <https://is.mpg.de/publications/herzog_momentum_2016>
- **类型：** paper / whole-body-control / centroidal-momentum
- **入库日期：** 2026-11-07
- **核对版本：** arXiv:1410.7284v2（2015-08-07），21 页；PDF SHA-256 `b060ab1987b9fa21bd27cb906504256f5218562f5bcb4997b15729d426dc14c0`。期刊卷期为 2016 年 40(3):473–491。
- **核对范围：** §1–7、图 1–11、表 1–4、式 (1)–(25) 与参考文献；记录 §4 真机结构、低层测力跟踪、状态估计与 CAD 模型误差，§5 时延对照、平衡、跟踪与接触切换，§6 层级实际设置与对比，§7 结论及行走规划限制。
- **通读：** 已完成
- **开源状态：** v2 正文及 MPI-IS 书目未给出复现实验的官方代码入口；§5 脚注指向 [作者实验视频](https://www.youtube.com/watch?v=jMj3Uv2Q8Xg)。未执行上游实验。

## 关键内容摘录

- **运动方程（式 1）：** $M(q)\ddot q+N(q,\dot q)=S^\top\tau+J_c^\top\lambda$；$S=[I_{n\times n}\ 0]$ 表示欠驱动，浮动基为前 / 后 6 个未驱动自由度；$N$ 含科氏、离心、重力、摩擦；$\lambda$ 为广义接触力。接触固定约束 $J_c\ddot q+\dot J_c\dot q=0$（式 2），另有 CoP 在支撑多边形内、摩擦锥（用棱锥线性化）、力矩与关节限位。
- **运动方程分解（§2.3，论文贡献之一）：** 拆成驱动行 $M_u\ddot q+N_u=\tau+J_{c,u}^\top\lambda$（式 12）与最后 6 行浮动基行 $M_l\ddot q+N_l=J_{c,l}^\top\lambda$（式 13）；后者是整机 Newton–Euler 方程（动量变化 = 外力）；$\tau=M_u\ddot q+N_u-J_{c,u}^\top\lambda$（式 14）可消去，优化变量从 $2n+6+6c$ 降到 $n+6+6c$。1 kHz 是 14 DoF 真机的控制环口径，不是 25 DoF 仿真计时。作者称相关工作通常忽略该分解。
- **质心动量矩阵（§3.1）：** $h=H_G(q)\dot q$（式 19，$h=[h_{lin};h_{ang}]$ 取在质心），$\dot h=H_G\ddot q+\dot H_G\dot q$（式 20）；Newton–Euler 形式 $\dot h=\begin{bmatrix}I&0&\cdots\\ [x_i-x_{cog}]_\times&I&\cdots\end{bmatrix}\lambda+\begin{bmatrix}mg\\0\end{bmatrix}$（式 21），质心速度 $\dot x_{cog}=h_{lin}/m$。动量变化率因此既可当运动学任务（$\ddot q$ 的函数）也可当力任务（$\lambda$ 的函数）；作者主张用式 21，免去数值求 $\dot H_G$ 带来的噪声。$H_G$ 引自 Orin & Goswami, *Centroidal Momentum Matrix of a humanoid robot: Structure and Properties*, IROS 2008。
- **控制：** 对式 21 线性化设计 LQR 反馈，得到线 / 角动量耦合的最优增益，代替各接触构型手调 PD；层级 QP 保证物理一致性为最高优先级。
- **计时与任务：** §5.1 表 1、图 5 对比 25 DoF 整体模型在仿真迈步中的最坏求解时间（5→3 ms）。14 DoF 真机双支撑表 2 最大求解 0.9 ms，单支撑任务表 4 记 1.05 ms；两者不要混为硬截止保证。§5 实验含外力推扰、活动支撑、支撑切换与摆动脚跟踪；图 11 峰值推力约 270 N 仅指该次单脚案例。
- **结论与局限：** 实验在 Sarcos 液压力矩控制人形上展示单脚 / 双脚平衡与推扰恢复；作者指出未来需接更高层规划器以支持行走；模型误差与计算复杂度是实际部署的限制。

**对 wiki 的映射：** [`centroidal-dynamics.md`](../../wiki/concepts/centroidal-dynamics.md)、[`floating-base-dynamics.md`](../../wiki/concepts/floating-base-dynamics.md)、[`contact-dynamics.md`](../../wiki/concepts/contact-dynamics.md)

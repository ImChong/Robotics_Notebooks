---
type: entity
project_id: raissi-pinn-jcp-2019
doi: "10.1016/j.jcp.2018.10.045"
project: https://maziarraissi.github.io/PINNs/
code: https://github.com/maziarraissi/PINNs
tags: [simulation, system-identification, brown, upenn]
status: complete
updated: 2026-12-01
summary: "经典 PINN 用网络近似未知场，以自动微分计算偏微分方程残差，并用初值、边界或观测联合约束；逆问题还可估计给定算子中的物理参数。"
related:
  - ../concepts/system-identification.md
  - ../methods/joint-actuator-parameter-identification.md
  - ../methods/sim2real-joint-sysid-experiment-design.md
sources:
  - ../../sources/papers/raissi_pinn_jcp_2019.md
  - ../../sources/sites/raissi-pinn.md
  - ../../sources/repos/raissi-pinn.md
original:
  - ../../sources/papers/raissi_pinn_jcp_2019.md
---

# Physics-Informed Neural Networks (PINNs)｜物理信息神经网络：用方程残差求解与辨识

## 一句话定义

PINN 用神经网络表示待求的物理场，把控制方程的残差与观测、初值或边界条件的误差一并最小化。方程形式已知时，还可联合估计其中的未知系数。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| PINN | Physics-Informed Neural Network | 在训练目标中引入物理方程与条件 |
| PDE | Partial Differential Equation | 描述未知场在时间和空间中如何变化 |
| AD | Automatic Differentiation | 对网络关于时空坐标求导以构造残差 |
| IRK | Implicit Runge–Kutta | 论文离散时间分支采用的隐式时间推进结构 |

## 为什么重要

只有少量观测时，许多函数都能插值测量点，却不一定描述同一种动力学。PINN 把控制方程当作额外约束，能在缺少标注值的位置仍提供训练信号。它不保证每点都严格满足方程，也不会自动弥补错误的物理模型。

| 核心信息 | 内容 |
| --- | --- |
| 作者 | Maziar Raissi、Paris Perdikaris、George Em Karniadakis |
| 机构 | 布朗大学、宾夕法尼亚大学 |
| 发表 | Journal of Computational Physics 378:686–707，2019；[DOI](https://doi.org/10.1016/j.jcp.2018.10.045) |
| 版本 | 2017 年有正、反问题两篇配套预印本，链接见资料归档 |

## 核心原理

以 Burgers 黏性方程为例，给网络输入时空坐标 $(t,x)$ 输出解 $u_\theta$，对它自动微分得到 $u_t,u_x,u_{xx}$，组成 $r=u_t+\lambda_1u u_x-\lambda_2u_{xx}$。最小化有标签点的解误差与配点处的残差误差。正问题固定两个系数，反问题把它们一起训练；两者都要声明方程结构。论文的离散时间分支不同：网络输出 IRK 各阶段，用积分格式把阶段状态与观测快照相连，不用相同的时空残差采样。

```mermaid
flowchart LR
  coords["时空坐标"] --> net["网络拟合物理场"]
  cond["初值、边界或观测值"] --> fit["有标签点上的误差"]
  net --> fit
  net --> deriv["自动微分得到时空导数"]
  deriv --> residual["按给定方程构造残差"]
  coeff["系数固定或参与优化"] --> residual
  fit --> loss["联合损失"]
  residual --> loss
  loss --> update["更新解网络与可训练系数"]
  update --> net
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant S as Burgers.py
  participant M as scipy.io.loadmat
  participant N as PhysicsInformedNN
  participant O as TensorFlow L-BFGS-B
  S->>M: 读取 burgers_shock.mat 的 x、t 和参考解
  M-->>S: 返回时空网格和参考场
  S->>S: 抽样初边值，生成并拼接残差配点
  S->>N: 构建 net_u、net_f 与联合均方误差
  S->>N: 调用 train
  N->>O: 以全批数据最小化 loss
  O-->>N: 更新解网络参数
  S->>N: 调用 predict 预测整张网格
  N-->>S: 返回 u_pred 和 f_pred
  S->>S: 对参考场计算相对 L2 误差
```

时序按作者的 [连续时间正问题入口](../../sources/repos/raissi-pinn.md) 绘制。反问题另有脚本，在损失中引入可训练系数；本次未复跑旧版 TensorFlow 训练。

## 实验与对比

| 问题 | 论文实例 | 如何读结果 |
| --- | --- | --- |
| 连续时间正问题 | 附录 A.1 的 Burgers：100 个初值/边界有标签点，另用约 10,000 个残差配点；Fig. A.6 的相对 L2 误差为 6.7×10⁻⁴ | 配点不需已知解，但仍消耗计算；误差是该设定对参考解的比较，不是所有 PDE 的保证 |
| 连续时间反问题 | §4.1 的圆柱绕流 Navier–Stokes；附录 B.1 的 Burgers 从 2,000 个时空样本联合拟合解与两个系数 | 已给定候选算子和所需变量，检验的是系数估计；不是从零发现任意方程 |
| 离散时间建模 | §3.2 的 Allen–Cahn 正问题、§4.2 的 KdV 逆问题 | Runge–Kutta 把网络与数值方法结合；观测快照稀疏不意味着可任意外推 |

## 结论

PINN 的价值是让稀疏观测和已知方程共同约束未知量，而非替代经典求解器。

- 先复现 Burgers 正问题，分别看解误差、独立配点残差和边界误差。
- 反问题改变观测位置、噪声与初值，检查参数能否在多次训练和独立测试中稳定辨识。
- 用有限差分、有限元或经典辨识做基线；比较误差时同时报训练代价与数据量。

## 工程实践

机器人应用可从已知结构的简化动力学入手，例如用位移、输入和时间拟合连续曲线，同时约束质量、阻尼模型。先设计能激励参数的试验，再用没参与训练的轨迹比较 [传统关节辨识](../methods/joint-actuator-parameter-identification.md)。这是迁移练习，不是 2019 论文验证过的真机结果。原始代码和实例数据开放，依赖说明见[源码归档](../../sources/repos/raissi-pinn.md)。

## 局限与风险

配点处的小残差不是全域误差界，尖锐层和高维域尤其依赖采样与优化。测量不足时，一组低损失参数未必唯一；错误物理假设也会把解推向错误方向。论文没有宣称取代有限元等成熟求解器，也未给出对任意 PDE 的收敛或噪声鲁棒性保证。

## 关联页面

- [系统辨识](../concepts/system-identification.md)：区分结构选择、参数估计与交叉验证。
- [关节执行器参数辨识](../methods/joint-actuator-parameter-identification.md)：机器人数据上的传统对照。
- [关节 SysID 实验设计](../methods/sim2real-joint-sysid-experiment-design.md)：先检查可辨识性及激励条件。

## 参考来源

- [JCP 正式论文与 2017 预印本归档](../../sources/papers/raissi_pinn_jcp_2019.md)
- [作者讲解](../../sources/sites/raissi-pinn.md) · [配套代码](../../sources/repos/raissi-pinn.md)

## 推荐继续阅读

- [2017 Part I：正问题](https://arxiv.org/abs/1711.10561)；[Part II：反问题](https://arxiv.org/abs/1711.10566)。

---
type: entity
status: complete
updated: 2027-01-02
project_id: paper-hybrid-analytic-differentiability
arxiv: "2612.29429"
tags: [paper, simulation, differentiable-physics, system-identification, trajectory-optimization]
original: ../../sources/papers/hybrid-analytic-differentiability-arxiv-2612-29429.md
sources:
  - ../../sources/papers/hybrid-analytic-differentiability-arxiv-2612-29429.md
related:
  - ../concepts/differentiable-simulation.md
  - ../methods/trajectory-optimization.md
  - ../methods/joint-actuator-parameter-identification.md
  - ./mujoco-warp.md
  - ./paper-supermimic.md
summary: "在不改变 MuJoCo Warp 正向仿真模型的条件下，把接触求解器的隐式微分、GPU 核自动微分和刚体树自定义解析梯度组合为可选反传。"
authors:
  - "Eliot Xing"
  - "Eric Heiden"
  - "Miles Macklin"
institutions: [cmu, nvidia]
---

# 混合解析可微物理仿真 / Hybrid Analytic Differentiability for Physics Simulation

> 署名核对（2027-01-02）：[arXiv:2612.29429v1 作者元数据](https://arxiv.org/abs/2612.29429v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2612.29429v1 同版本原文署名区](https://arxiv.org/html/2612.29429v1)，核对论文标题；明确匹配的已注册机构：Carnegie Mellon University、NVIDIA。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

正向照常跑 MuJoCo；反向对求解器最终解使用隐式微分，对其他部分分别用自动微分和手写解析梯度，而不是把所有求解迭代录下来逐次反传。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| AD | Automatic Differentiation | 自动微分 |
| VJP | Vector–Jacobian Product | 用输出侧梯度与雅可比相乘，不必显式生成完整矩阵 |
| RNE | Recursive Newton–Euler | 刚体树的递归逆动力学 |
| MJWarp | MuJoCo Warp | 论文实现的 GPU 批量仿真后端 |

## 为什么重要

有接触的仿真经常要多次迭代才能解出加速度。展开迭代会把每次迭代的状态带进反传；这篇论文改为对最终解的最优性条件求导。单步缓存不再随求解器迭代次数增长，但世界数量和 rollout 长度仍增加显存开销。

## 方法与核心原理

1. **接触约束求解。** 对软约束原问题的平稳条件求导。反向把积分器的输出梯度传回加速度，再在记录解处重建前向求解器使用的 Hessian 并做一次约束伴随线性求解；不展开牛顿迭代，也不是假定总反传只做一次线性求解。
2. **连续核。** 对可重放的无循环计算和接触几何用自动微分。固定离散接触对、碰撞见证及约束分区，仍可微分其接触距离、位置和法向；不能把这解释为对触地、脱离或见证切换本身处处可微。
3. **刚体树。** 对运动学、惯性和偏置力的递归使用自定义 VJP；利用 RNE 的位置梯度避免显式构造质量矩阵对构型的完整导数。前向仍使用原有算法。

```mermaid
flowchart TD
  A["输入状态、控制与仿真模型"] --> B["原有 MuJoCo Warp 正向求解和积分"]
  B --> C["记录最终解与选中的接触几何"]
  C --> D["从损失反传到加速度"]
  D --> E["重建 Hessian 并求约束伴随"]
  E --> F["局部核自动微分与刚体树解析 VJP"]
  F --> G["累加到输入梯度"]
```

## 评测与对比

| 任务 | 作者报告 | 不代表 |
|---|---|---|
| 弹跳、滑动、牛顿摆、多米诺初值优化 | 100 次更新后，四项平均归一化进度均超过 0.98 | 98% 成功率 |
| Go1 跳跃、疾跑、倒立、旋转 | 160 次更新后在仿真中生成开环轨迹 | 真机闭环部署 |
| Go1 / G1 / Franka 系统辨识 | 固定 PD 参数、在仿真参考轨迹拟合物理参数，损失降逾三个数量级 | 真机参数辨识或任意参数同时可辨识 |
| Go1 跳跃性能，RTX 5090、1024 个并行环境 | 10 次 Newton、20 次线搜索、启用热启动，160 次更新约 2 分 7 秒 vs 1 小时 25 分 45 秒 | 通用单步 40.6 倍加速；对照 MJX 为支持多迭代求导换成固定长度扫描 |

## 工程实践

固定提交的 `wp.Tape` 封装会检查支持条件。每个记录步需独立的输出 `Data`，不能原地覆盖前一状态。回传支持范围依求解器、积分器、执行器和接触类型而异；在这个提交上，不应把论文里报告的刚体系统辨识直接当成公开刚体步进支持任意模型参数求导。先在目标配置做短时域梯度校验，分别检查不改变接触模式的微扰和跨模式切换，别拿后者的有限差分误差当成解析反传正确性的单一判据。

```mermaid
sequenceDiagram
  participant U as 优化循环
  participant T as Warp Tape
  participant F as MJWarp step
  participant B as step_backward
  U->>T: 记录独立输入和输出 Data
  T->>F: 检查支持条件并执行原正向
  T->>T: 登记自定义反传规则
  U->>T: backward(loss)
  T->>B: 传递输出梯度
  B->>B: 重放几何，解伴随并计算 VJP
  B-->>U: 累加输入梯度
```

## 局限

求得的是记录接触分支在解附近的梯度；正向未充分收敛、时域太长、摩擦分支切换时，梯度可能不足以给出可靠优化方向。论文长时域任务可采用截断反传。源码固定版本检查只确认调用和支持条件，没有运行 GPU 或论文基准。

## 关联

- [MuJoCo Warp](./mujoco-warp.md)：引擎和公开反传实现，不另建重复项目节点。
- [SuperMimic](./paper-supermimic.md)：从仿真转移数据拟合可微世界模型，对学到的模型做想象与反传；本论文则对仿真步自身求局部梯度，不能互换。
- [可微仿真](../concepts/differentiable-simulation.md) · [轨迹优化](../methods/trajectory-optimization.md) · [执行器参数辨识](../methods/joint-actuator-parameter-identification.md)。

## 结论

核心收益来自区分「对求解过程求导」和「对收敛结果求导」。要复用它，先锁定模型特性和代码版本，再用自己的接触场景同时验证梯度和优化结果。

## 参考来源与继续阅读

- [arXiv v1 正文与附录](https://arxiv.org/pdf/2612.29429v1) · [原文与源码核对](../../sources/papers/hybrid-analytic-differentiability-arxiv-2612-29429.md)。
- [MuJoCo Warp 固定版本后端](https://github.com/google-deepmind/mujoco_warp/tree/e0dedc0b22b5ed59d4de7940fd3c308792b2414a/mujoco_warp/_src/backward)。

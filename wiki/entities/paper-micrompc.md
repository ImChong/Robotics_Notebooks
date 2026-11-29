---
type: entity
project_id: micrompc-koopman-precompiled
arxiv: "2611.34597"
project: https://www.deveshnath.com/projects/micrompc/
code: https://github.com/trustworthyrobotics/microMPC
tags: [paper, mpc, world-model, optimal-control, georgia-tech]
status: complete
updated: 2026-11-29
summary: "μMPC 将 Koopman 提升动力学预编译为只优化动作的二次规划，缓存固定原始算子，在不同设备上权衡求解速度、约束和模型误差。"
original:
  - ../../sources/papers/micrompc_arxiv_2611_34597.md
sources:
  - ../../sources/papers/micrompc_arxiv_2611_34597.md
  - ../../sources/repos/micrompc.md
related:
  - ../methods/model-predictive-control.md
  - ../methods/nonlinear-model-predictive-control.md
  - ./paper-lewm.md
---

# μMPC：Koopman 预编译加速非线性与世界模型控制 / Microsecond-Scale Nonlinear and World Model Control from Edge to GPU via Koopman-Linearized Precompilation

## 一句话定义

把学习到的动力学转成可提前计算的未来输出映射；在线 MPC 不优化整段潜变量轨迹，只找动作序列并滚动执行第一步。

## 英文缩写速查

| 缩写 | 英文全称 | 本文用途 |
|---|---|---|
| MPC | Model Predictive Control | 根据当前观测滚动重算未来动作 |
| KC-QP | Koopman-Compiled Quadratic Program | 消去提升轨迹后的动作空间二次规划 |
| PD | Primal-Dual | 原始/对偶优化迭代，处理线性不等式 |
| DAgger | Dataset Aggregation | 用当前控制器遇到的分布扩充训练样本 |
| MCU | Microcontroller Unit | Crazyflie 实验中的受限计算平台 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 佐治亚理工学院（Georgia Institute of Technology） |
| 资料 | Devesh Nath、Glen Chou；[arXiv:2611.34597v1](https://arxiv.org/abs/2611.34597)，2026-11-25 |
| 实现 | [MIT 官方仓库](https://github.com/trustworthyrobotics/microMPC)，含求解与学习模块、四旋翼和双臂绳索模型及示例 |

## 为什么重要

高维潜变量便于拟合视觉和机器人动力学，却不一定要作为在线决策变量。如果能提前得到每步动作对未来任务输出的影响，在线复杂度主要由时域与动作维数决定，而不必反复展开并优化整个潜状态。

## 核心原理

1. **提升与消元。** 把物理状态或图像特征编码为提升状态 `z`，学习线性递推 `z_{t+1}=Az_t+Bu_t`。给定 `z_0`，预计算其对输出的映射和动作到输出的有限时域矩阵；只优化堆叠动作 `U`，决策维数为时域 `H` 乘每步动作维数 `n_u`。
2. **固定原始算子。** 对改变的参考与线性约束更新线性项和对偶变量；预编译的原始逆矩阵或因子可复用。非线性障碍仍需外层局部线性化；改变模型、时域和代价权重等固定问题规格可能需要重建缓存。
3. **让动力学学会被控制。** 可微的 KC-QP 在训练时给出动作偏差监督，DAgger 式采样扩充闭环访问分布。建模误差小并不保证关键动作方向有足够可控性。

```mermaid
flowchart LR
  D["闭环样本与控制监督"] --> L["学习编码与线性提升动力学"]
  L --> C["预编译输出映射与固定原始算子"]
  C --> Q["动作空间 KC-QP"]
  O["当前观测编码、目标与约束"] --> Q
  Q --> A["原始对偶迭代或固定系统直接求解"]
  A --> U["执行第一步并重新观测"]
  U --> O
```

## 源码运行时序图

对应官方 [名义仿真入口](https://github.com/trustworthyrobotics/microMPC/blob/515e99eaae48379a3dc2f2b950dbe454db2c35ff/examples/quadrotor/plan/plan_nominal.py)及 [PrimalDualMPC](https://github.com/trustworthyrobotics/microMPC/blob/515e99eaae48379a3dc2f2b950dbe454db2c35ff/solver/primal_dual.py)，不表示真机固件。

```mermaid
sequenceDiagram
  participant E as plan_nominal
  participant M as JAX 编码与检查点
  participant S as PrimalDualMPC
  participant C as condensation 缓存
  participant P as 仿真动力学
  E->>M: load_checkpoint_jax 并准备状态编码
  E->>S: 初始化时域、权重和动作上下界
  S->>C: 加载或构建预测映射及固定因子或逆矩阵
  C-->>S: 返回预计算数组
  E->>S: warmup 编译求解路径
  loop 每次 MPC 更新
    E->>M: encode_jit 当前物理状态
    E->>S: solve 当前 z 与目标
    S-->>E: 返回动作序列及独立求解计时
    E->>P: dynamics_step_jit 仅执行第一动作
    P-->>E: 新状态并检查位置容差
  end
```

## 工程实践与评测

| 设置 | 作者报告 | 如何读 |
|---|---|---|
| 平面四旋翼、桌面 CPU、H=35 | 23 μs 中位 | 只有动作约束，表 I；加入障碍同设定 0.277 ms |
| Crazyflie 168 MHz、H=75 | 飞行中求解 24.57 ms | 是固定系统直接解；含状态获取和通信的完整回路约 15 Hz |
| Go2 4096 维提升、H=25 | 4.472 ms 中位 | 纯动作约束，含参考生成与编码；H=100 对应 13.295 ms |
| 2048 维视觉模型 | 绳索 0.725 ms、94%；Reacher 0.427 ms、62% | 表 VIII 的求解耗时和仿真成功率分开；实际 Kuka 方块另报 0.483 ± 0.130 ms |

已用公开 NumPy 模块核验：构造三步小例，预测映射结果与显式递推一致到浮点误差，第二次读取同一映射缓存命中。未运行完整 JAX 仿真、GPU 或真机。性能复现应分别记录首编译、模型编码与参考生成、求解、通信及执行，不只测缓存后的优化内核。

## 与其他工作对比

- [LeWM](./paper-lewm.md) 代表潜空间预测与候选动作搜索；μMPC 用可线性预编译的动力学取代反复潜状态 rollout，以此换取有约束求解速度。表 VIII 的任务、模型与求解器整体不同，不能将倍数仅归因于求解器。
- 与论文的 TinyMPC 对比，μMPC（Woodbury）为无约束学习模型，TinyMPC 为含动作限幅的悬停线性化模型，终端代价也不同；该表不是同一 QP 下的求解器竞速。相比之下，表 II 还提供了与 OSQP 求解相同 KC-QP 的对照。

## 局限与风险

- 固定算子依赖固定模型、预测时域及代价；提升维数虽不进入决策维数，仍影响编码、缓存和预测映射的成本。
- 局部约束线性化及经验避障裕量受模型偏差、初始解与迭代预算影响；不能把线性残差指标当真机安全保证。
- 开源例程未覆盖论文所有部署，未确认 Crazyflie 固件、Go2 和 Reacher 同款入口。

## 结论

对控制维数较小、能找到有效线性提升的系统，预编译可显著减少每次 MPC 重算的负担。

- 从同一优化问题的求解器比较开始，区分算法优势与控制问题差异。
- 分别验证预测误差、动作可控性及约束残差，再约束端到端预算。
- 选择部署设备时同时考虑时域、缓存空间、同步与通信，不将微秒最优值外推到复杂任务。

## 关联页面

- [模型预测控制](../methods/model-predictive-control.md) · [非线性 MPC](../methods/nonlinear-model-predictive-control.md) · [LeWM](./paper-lewm.md)
- [经典控制纵深路线](../../roadmap/depth-classical-control.md)

## 参考来源

- [论文全文归档](../../sources/papers/micrompc_arxiv_2611_34597.md)
- [官方代码、权重与实测范围归档](../../sources/repos/micrompc.md)

## 推荐继续阅读

- [作者项目页](https://www.deveshnath.com/projects/micrompc/)
- [官方求解器及示例](https://github.com/trustworthyrobotics/microMPC)

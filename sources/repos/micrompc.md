# μMPC 官方源码与模型 / μMPC Official Implementation and Models

- **原址：** https://github.com/trustworthyrobotics/microMPC
- **项目页：** https://www.deveshnath.com/projects/micrompc/
- **论文：** [arXiv:2611.34597v1](../papers/micrompc_arxiv_2611_34597.md)
- **核验版本：** [515e99eaae48379a3dc2f2b950dbe454db2c35ff](https://github.com/trustworthyrobotics/microMPC/tree/515e99eaae48379a3dc2f2b950dbe454db2c35ff)，MIT（第三方资产另有许可）。
- **核对范围：** README、许可与项目页；预训练权重路径、名义仿真入口、预测映射、QP 因子缓存、原始–对偶求解与训练模块。
- **通读：** 已完成

## 可核验的入口与边界

- [名义仿真脚本](https://github.com/trustworthyrobotics/microMPC/blob/515e99eaae48379a3dc2f2b950dbe454db2c35ff/examples/quadrotor/plan/plan_nominal.py)载入 `examples/quadrotor/models/KO_quadrotor.pt`，预热 JAX，滚动执行计划第一动作。项目另包含 `examples/rope_manipulation/models/KO_rope/last.ckpt` 与视觉绳索示例。
- [预测映射与缓存](https://github.com/trustworthyrobotics/microMPC/blob/515e99eaae48379a3dc2f2b950dbe454db2c35ff/solver/condensation.py)和 [PrimalDualMPC](https://github.com/trustworthyrobotics/microMPC/blob/515e99eaae48379a3dc2f2b950dbe454db2c35ff/solver/primal_dual.py)可从固定源码核验；未见论文同款 Crazyflie 固件、四足与 Reacher 运行入口，不把论文全部结果视为已复现。
- 本地直接调用该版 NumPy 模块：三步、两维提升状态的仿射预测与显式递推的最大绝对差约 1.11 × 10⁻¹⁶；临时目录第二次映射读取命中缓存。没有运行 JAX 闭环仿真、GPU 或真机，也未复刻速度数据。

- **Wiki：** [μMPC](../../wiki/entities/paper-micrompc.md)

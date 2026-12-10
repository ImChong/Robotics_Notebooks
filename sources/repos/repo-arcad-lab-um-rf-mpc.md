# ARCaD-Lab-UM/RF-MPC：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/ARCaD-Lab-UM/RF-MPC
- **入库日期：** 2026-12-10
- **核对范围：** 在提交 `e85899bf` 核对 `README.md`、`LICENSE`、`MAIN.m`、`fcns/dynamics_SRB.m`、`fcns_MPC/fcn_get_ABD_eta.m` 与 `fcns_MPC/fcn_get_QP_form_eta.m`
- **通读：** 已完成
- **核对的提交：** `e85899bf0ea81613ea374aeccc4a41e1b36f1ff8`
- **README：** https://github.com/ARCaD-Lab-UM/RF-MPC/blob/e85899bf0ea81613ea374aeccc4a41e1b36f1ff8/README.md
- **维护方短描述：** Representation-Free Model Predictive Control for Dynamic Quadruped
- **文档段落：** 入门指引、引用信息
- **核对结论：** 该仓库实现了《Representation-Free Model Predictive Control for Dynamic Motions in Quadrupeds》(IEEE T-RO 2021) 对应的 MATLAB 单刚体（SRB）四足机器人 MPC 仿真框架。主入口 `MAIN.m` 支持步态选择（如 bounding 步态调用 `fcn_FSM_bound` 与 `fcn_bound_ref_traj`），在每个控制周期通过 `fcn_get_ABD_eta` 基于旋转矩阵李代数变分线性化（VBL）生成离散线性系统矩阵 `(A, B, D)`，由 `fcn_get_QP_form_eta` 组装含摩擦锥与垂直力上下界的二次规划并用 `quadprog` 或外部 `qpSWIFT` 求解地面反力增量，随后通过 `ode45` 对 `dynamics_SRB` 进行前向积分并动画可视化。项目采用 MIT 许可，仅依赖 MATLAB 及 Optimization Toolbox（可选外部 `qpSWIFT` 求解器）。
- [README.md](https://github.com/ARCaD-Lab-UM/RF-MPC/blob/e85899bf0ea81613ea374aeccc4a41e1b36f1ff8/README.md)
- [MAIN.m](https://github.com/ARCaD-Lab-UM/RF-MPC/blob/e85899bf0ea81613ea374aeccc4a41e1b36f1ff8/MAIN.m)
- [fcns_MPC/fcn_get_ABD_eta.m](https://github.com/ARCaD-Lab-UM/RF-MPC/blob/e85899bf0ea81613ea374aeccc4a41e1b36f1ff8/fcns_MPC/fcn_get_ABD_eta.m)
- [fcns_MPC/fcn_get_QP_form_eta.m](https://github.com/ARCaD-Lab-UM/RF-MPC/blob/e85899bf0ea81613ea374aeccc4a41e1b36f1ff8/fcns_MPC/fcn_get_QP_form_eta.m)

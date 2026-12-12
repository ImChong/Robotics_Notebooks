# FEAP MuJoCo 部署（E3 ONNX）｜固定一手资料核对

- **类型：** repos
- **一手原文：** <https://github.com/JackHan-Sdu/Feap_Mujoco_deployment/blob/59035b8d5bd3e4f3ee1c56b3ec95ade1b6d00b01/README.md>
- **核对范围：** 固定部署 README 和已有源码追溯，核对 ONNX、配置、仿真场景及故障定位。
- **核对日期：** 2026-12-12
- **通读：** 已完成

## 核对要点

入口读取 configs/e3.yaml，用 Encoder 与 Actor 两个 ONNX，键盘和手柄互斥。文档区分策略与模拟器步，配置中 simulation_dt 的示例为 0.002。

## 工程应用与适用边界

验收优先做模拟器静态接口对拍，分别核查两模型输入、关节映射及 PD 参数。

这仓提供仿真部署和验证，没有复现论文训练或真机性能。

# Legbot Lab（四足 Isaac Lab RL 与 Sim2Real 部署）｜固定一手资料核对

- **类型：** repos
- **一手原文：** <https://github.com/Robot-Nav/legbot_lab/blob/c29e1cc5ca839444bd25bb61cc436a94ebf317cf/README.md>
- **核对范围：** PPO 与 PPO-CTS-MOE 固定分支 README：架构、仿真配置、观测、导出和限制。
- **核对日期：** 2026-12-12
- **通读：** 已完成

- [PPO-CTS-MOE 固定 README](https://github.com/Robot-Nav/legbot_lab/blob/124fe72eaab9a2d1f529d339d93ff2e21ffcbaca/README.md)
- [轮足 WF-CTS-MOE 不同观测契约](https://github.com/Robot-Nav/legbot_lab/blob/0318aee2a7a0c1ebc20912f23c46d3c761f73d89/README.md)

## 核对要点

PPO 基线单帧策略观测 45 维、历史 10 帧展平得到 450 维；Critic 是单帧 45 测量加 218 特权维度。PPO-CTS-MOE 用八个学生编码专家，部署只跑学生。

## 工程应用与适用边界

先固定分支与机器人文件，再检查导出的策略要求的历史维、接触假设和 ONNX I/O；不要把 WF 分支的轮足观测数混入足式 PPO。

本次只读固定分支文档，并未启动 Isaac Lab、MuJoCo 或实体机器人。

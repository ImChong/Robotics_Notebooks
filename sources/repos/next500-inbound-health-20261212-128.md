# LejuLab-Deploy：原文核对

- **类型：** repos
- **固定原文：** <https://github.com/LejuRobotics/LejuLab-Deploy/blob/master/README.md>
- **核对范围：** 官方 README 的模块图、仿真与实物运行分层；README Git blob bd81641ba3ec2a3a2ea4a6851e9baa1967e0c19b。
- **通读：** 已完成

乐聚列出 Roban、Kuavo 多版本；MuJoCo 后端与实物 I/O 分开，CycloneDDS/iceoryx 负责进程间通信。

先按本体及控制模式确认接口，避免仿真参数与物理部署直接互用。

项目声明的机型支持不是各型号的统一实测性能。

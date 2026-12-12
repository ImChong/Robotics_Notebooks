# carm-lerobot（CVTE CARM × LeRobot）｜固定一手资料核对

- **类型：** repos
- **一手原文：** <https://github.com/cvte-robotics/carm-lerobot/blob/31b1349bc1906765dd522324659a07bd7d281c10/README.md>
- **核对范围：** 固定 MAXHUB README 的 A3 SDK、采集/回放、ACT/Diffusion 与 SmolVLA/Pi0/Pi0.5/WALL-OSS 示例。
- **核对日期：** 2026-12-12
- **通读：** 已完成

## 核对要点

README 按采集→回放→训练→部署组织入口，支持多种策略的不同数据及 checkpoint 参数；例如 ACT 和 Diffusion 按作者示例加载各自的 pretrained_model，不能交叉复用网络产物。

## 工程应用与适用边界

把相机键、关节顺序、量纲和 checkpoint 上的训练数据配置同存；部署前先核对离线回放的命令与状态。

README 是单个 SDK 与硬件集成的证据，不证明每个策略都有同一真机表现；本次未接入机械臂。

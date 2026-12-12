# 传统运动控制方法栈（Model-based）：原文核对

- **类型：** 原作者页面的本地导出核对
- **原始链接：** <https://roboparty.feishu.cn/wiki/GvUxwKVeNiGa7kku6vEcvqfKn87>
- **阅读版本：** [库内原文快照](../raw/feishu_humanoid_motion_control_know_how_full_2026-07-14.md)，SHA-256 `d703012eab635f5442a382d61e0af036f89a47733b5ad5eeded22a7eb484f052`
- **通读：** 已完成

## 原文脉络

Model Base 主线以 OCP 开篇，分别用 LIP+ZMP、SLIP+VMC、WBD+WBC、SRBD+凸 MPC、质心 NMPC 串起建模与控制；状态估计另列，并非第六种控制器。

## 阅读边界

对照模型时固定测试接触与速度，分别记录求解超时、接触约束违背和跟踪误差；模型更精细不自动意味着时延预算内更稳定。

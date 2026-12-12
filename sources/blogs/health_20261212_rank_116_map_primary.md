# 深度强化学习运动控制方法（Learning-based）：原文核对

- **类型：** 原作者页面的本地导出核对
- **原始链接：** <https://roboparty.feishu.cn/wiki/GvUxwKVeNiGa7kku6vEcvqfKn87>
- **阅读版本：** [库内原文快照](../raw/feishu_humanoid_motion_control_know_how_full_2026-07-14.md)，SHA-256 `d703012eab635f5442a382d61e0af036f89a47733b5ad5eeded22a7eb484f052`
- **通读：** 已完成

## 原文脉络

原文学习路线先区分强化学习和传统控制；Learning Base 从 MDP 与回报展开，再比较教师–学生、运动参考和部署。示例用于解释结构，不是完成整机验收的训练脚本。

## 阅读边界

固定观测、动作与地形条件，再做是否使用参考动作、是否使用特权观测的对照。部署记录推理和电机控制周期，两者不是同一频率。

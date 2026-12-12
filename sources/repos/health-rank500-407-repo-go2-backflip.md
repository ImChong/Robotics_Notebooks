# GO2 Backflip（Robot-Nav / PPO-backflip）：一手资料核对

- **一手原文：** <https://github.com/Robot-Nav/GO2_backflip/blob/954aa61ceb62c515689677f44a21e32109f6b62d/README.md>
- **核对范围：** PPO-backflip 固定 README 的方法、观测及结果讨论
- **通读：** 已完成

README 区分部署可用的 actor 观测和含模拟真值的 critic 观测，分别为60维和165维，说明并非全部训练观测都来自机载传感。

评估模拟中运动是否完成时需同时检查控制和仿真观测边界。

运动成功的仿真演示不代替硬件资格和安全验证。

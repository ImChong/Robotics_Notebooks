# ecat_servo：原文核对

- **类型：** repos
- **固定原文：** <https://github.com/kubabuda/ecat_servo/blob/main/README.md>
- **核对范围：** 官方 README 的 CiA402 逻辑、状态机与 STM32 实例；README Git blob a9cb309ee605ea6b5cf4f2685f2a59881b5920fa。
- **通读：** 已完成

状态机输出的是状态和动作旗标，由应用决定如何映射为实际驱动行为。

台架验证单独检查状态迁移、通信与硬件互锁。

协议状态并不是电气保护或安全认证。

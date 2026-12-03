# KRC Leg：Koshiro Robot Creator 四足单腿

- **原始资料：** [KRC-Leg 官方仓库固定提交 603b833](https://github.com/KoshiroRobot/KRC-Leg/tree/603b833515c7deceda124ff6e6acebe260e83b79) · [作者制作视频](https://www.youtube.com/watch?v=pmf5TI5mPWA)。
- **CAD：** [cad/KRC_Leg.zip](https://github.com/KoshiroRobot/KRC-Leg/blob/603b833515c7deceda124ff6e6acebe260e83b79/cad/KRC_Leg.zip) 内含 `KRC_Leg.step`，7,120,775 字节，ZIP 完整性检查通过。仓库许可证为 MIT。
- **配套代码：** [KRC-Actuator 5abb848](https://github.com/KoshiroRobot/KRC-Actuator/tree/5abb8482171ed2bd76223d1bfe3baabb3d0889c9)，见 [配套执行器归档](koshiro_krc_actuator.md)。
- **核对范围：** 2026-12-03 通读 KRC-Leg README、许可证、文件树并检查解包和 STEP 文件头；对照配套仓的腿部标定与指令处理源文件。视频留作直接入口，未把独立复现或逐帧观看计入通读。
- **通读：** 已完成

作者 README 明确腿仓为视频设计文件，执行器、驱动板、固件和 Raspberry Pi 工具另归在 KRC-Actuator。主机 `host/krcgui.py` 将膝输出角经 `host/krcleg.py` 标定和逆解映射到电机坐标，使用 `host/krcbus.py` 的传输路径收发控制与反馈。离线测试在 −175° 至 −46° 的连杆输入角网格上，以原角为分支参考，130 个可解点正逆解回环通过；这些不是物理机械限位，也未测试 CAN、台架载荷或整机步态。

**对 Wiki 的映射：** [KRC Leg](../../wiki/entities/krc-leg.md)。

# Proception 1 官方产品规格（ProDigi 的机器人本体）

- **原文：** <https://www.proception.ai/product/pro/gen1>
- **论文：** <https://arxiv.org/abs/2612.41434v1>
- **官方 ProDigi 发布仓库：** <https://github.com/Proception-AI/pro-digi>（源码预告）
- **通读：** 已完成
- **核对范围：** 2026-12-27 官方公开产品页主体与完整规格表，核对本体关节数量、通信与控制环、相机、触觉传感器、软件版本；未独立实测设备。

产品页标称本体固定基座总 59 DoF：10 臂、44 手/腕、3 腰、2 颈；每手 22 DoF（16 驱动指关节、4 欠驱动、2 腕），覆盖触觉皮肤。ProDigi 论文固定颈部关节，只发 57 维关节目标。硬件标称臂/腰/颈共享 1 kHz EtherCAT 底层控制，手 100 Hz 关节及驱动控制，用户命令 100 Hz Gigabit Ethernet，Jetson Orin 负责本体实时控制；论文动作输出/反馈 15 Hz 不等于上述内部控制时钟。头部 RealSense D555、双腕广角相机；论文使用三路图像和关节角，不声明直接使用触觉或深度。产品规格尚在初步阶段，不等于论文实测的所有硬件配置，也不代表完整 ProDigi 算法已开源。

- [论文原文归档](../papers/prodigi-arxiv-2612-41434.md)
- [发布仓库核对](../repos/prodigi.md)
- [实体](../../wiki/entities/paper-prodigi.md)

# SpotMicroAI 官方文档（ReadTheDocs）

> 来源归档（site / 官方文档）

- **标题：** SpotMicroAI Docs
- **类型：** site
- **URL：** <https://spotmicroai.readthedocs.io/en/latest/>
- **相关仓库：** <https://gitlab.com/custom_robots/spotmicroai>（迁移说明见 <https://github.com/FlorianWilk/SpotMicroAI>）
- **入库日期：** 2026-12-10
- **核对范围：** SpotMicroAI ReadTheDocs 全站主要章节（`Home`、`gettingStarted/`、`assembly/`、`simulation/`、`training/`、`kinematic/`），以及 GitHub 旧仓 `FlorianWilk/SpotMicroAI` README 迁移声明（注：`gitlab.com/custom_robots/spotmicroai` 网页受 Cloudflare 人机挑战限制未绕过读取）
- **通读：** 已完成
- **一句话说明：** SpotMicroAI 社区四足机器人官方构建与软件文档，覆盖 3D 打印组装、BOM 选型、PyBullet 12 点 Bezier 步态与 ARS 强化学习仿真、ROS 集成及 3-DoF 腿部逆运动学推导。
- **核对结论：** 官方文档给出基于 KDY0523 开源外观的完整 DIY 方案：12 个 MG996R 舵机 + PCA9685 I2C 驱动板 + Jetson Nano / Raspberry Pi 4 + MPU-6050 / HC-SR04 / RPi-Cam（早先曾试 Arduino Mega + RPi UART 但因速率不足放弃）；仿真栈提供 `spot_bullet/src/env_tester.py`（12 点 Bezier 步态）与 `spot_ars_eval.py`（带地形高度场和质量/摩擦随机化的 Augmented Random Search）及 ROS `spotmicroai showmodel.launch`；逆运动学文档给出了面向板端实时运行的解析几何 3-DoF 单腿 IK 推导。
- **沉淀到 wiki：** [`wiki/entities/spotmicro.md`](../../wiki/entities/spotmicro.md)

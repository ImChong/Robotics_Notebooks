# PetoiCamp/OpenCat-Quadruped-Robot

> 来源归档（repo）

- **标题：** OpenCat — Open-Source Quadruped Robot Framework
- **类型：** repo
- **链接：** <https://github.com/PetoiCamp/OpenCat-Quadruped-Robot>
- **许可证：** MIT
- **入库日期：** 2026-12-10
- **核对范围：** `PetoiCamp/OpenCat-Quadruped-Robot`（`main` 分支）的 `README.md` 与 `OpenCat.ino`、`src/io.h`、`src/reaction.h`、`src/skill.h`、`src/motion.h`、`src/taskQueue.h`、`serialMaster/ardSerial.py`
- **通读：** 已完成
- **一句话说明：** Petoi 开源四足/仿生机器宠物软件框架（NyBoard / ATmega328P 主线，现行 Bittle X / ESP32 平台代码位于 `OpenCatEsp32-Quadruped-Robot`）。
- **核对结论：** 仓库基于 Arduino 主循环驱动 IMU 读取、跌倒检测、任务队列与串口/红外指令解析，通过 `Skill` 结构体帧序列与 EEPROM 校准零偏控制 PCA9685 舵机；上位机可通过 `serialMaster/ardSerial.py` 下发指令与二进制技能帧。README 明确指出该仓库面向 legacy NyBoard 平台，Bittle X / Nybble Q 等新一代硬件需转向 `OpenCatEsp32-Quadruped-Robot`；硬件套件本身并非全开源 DIY 设计。
- **沉淀到 wiki：** [`wiki/entities/petoi-bittle-opencat.md`](../../wiki/entities/petoi-bittle-opencat.md)

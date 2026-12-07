# DynamixelSDK（ROBOTIS Dynamixel 协议 SDK）

> 来源归档

- **标题：** ROBOTIS Dynamixel SDK (Protocol 1.0/2.0)
- **类型：** repo
- **链接：** https://github.com/ROBOTIS-GIT/DynamixelSDK
- **机构：** 乐百机器人（ROBOTIS）
- **Stars：** ~595（2026-08）
- **许可：** Apache-2.0
- **文档：** https://emanual.robotis.com/docs/en/software/dynamixel/dynamixel_sdk/overview/
- **入库日期：** 2026-08-07
- **一句话说明：** Dynamixel 舵机官方多语言 SDK（C/C++/Python/C#/Java/MATLAB/LabVIEW/Arduino 等），覆盖 Protocol 1.0/2.0 报文通信与控制表读写。
- **沉淀到 wiki：** [dynamixel-sdk](../../wiki/entities/dynamixel-sdk.md)
- **核对范围：** 2026-12-07 通读 ROBOTIS e-Manual 的 DYNAMIXEL SDK Overview（协议、平台和客户端语言）及 `c1eb0e82` 的 README 与 `python/tests/protocol2_0/read_write.py`，核对 `port_handler.py`、`protocol2_packet_handler.py` 的读回接口。范围为 SDK 及其协议 2.0 Python 示例。
- **通读：** 已完成

---

## 核心定位

ROBOTIS 硬件生态的 **执行器协议基座**：上层 TurtleBot3、OpenMANIPULATOR、OpenCR、`dynamixel_hardware_interface`（ros2_control）、各开源手/臂项目均依赖本协议栈或兼容实现。

相关仓（组织内，不一一升格）：`Dynamixel2Arduino`、`dynamixel-workbench`、`dynamixel_hardware_interface`、`DynamixelShield`。

---

## 开源状态

**已开源** — Apache-2.0；eManual 完整。

---

## 对 wiki 的映射

- **wiki/entities/dynamixel-sdk.md**（新建）
- **wiki/entities/robotis.md** — hub
- **wiki/entities/en02-op.md** / **yale-openhand.md** 等第三方 Dynamixel 用户 — 可选回链

# XIAO Robot Lab（Spark）：旧安卓手机与 BLE 机器人底盘

- **原文：** [https://github.com/AYproject/XIAO-Robot-Lab](https://github.com/AYproject/XIAO-Robot-Lab)
- **固定版本：** `91294e55c490b2ed12216e1807dc1ee5c23c75ed`（2026-12-28 核查）
- **核对范围：** 中英文 README、协议文档、firmware/BASELINE 与 LICENSE、Android MainActivity/Manifest、XiaoApp 的计划与停止入口、SkillPlan/Protocol/StickyRobotClient、OpenAiGateway 解析入口、固件 sticky_remote 写入/终态/断开与协议头。
- **通读：** 已完成
- **验证：** 编译原 firmware/shared_protocol/robot_protocol.h 的合成断言，核对两个 lease/heartbeat、move/turn 超时边界、dance 超时；未烧录、构建 APK、启用付费语音或机器人运动。LICENSE 为 Apache-2.0。

## 核心一手资料

- [README](https://github.com/AYproject/XIAO-Robot-Lab/blob/91294e55c490b2ed12216e1807dc1ee5c23c75ed/README.md)
- [硬件版本](https://github.com/AYproject/XIAO-Robot-Lab/blob/91294e55c490b2ed12216e1807dc1ee5c23c75ed/firmware/BASELINE.md)
- [协议头](https://github.com/AYproject/XIAO-Robot-Lab/blob/91294e55c490b2ed12216e1807dc1ee5c23c75ed/firmware/shared_protocol/robot_protocol.h)
- [计划校验](https://github.com/AYproject/XIAO-Robot-Lab/blob/91294e55c490b2ed12216e1807dc1ee5c23c75ed/app/src/main/java/com/ayproject/xiaorobotphone/robot/SkillPlan.kt)
- [BLE 客户端](https://github.com/AYproject/XIAO-Robot-Lab/blob/91294e55c490b2ed12216e1807dc1ee5c23c75ed/app/src/main/java/com/ayproject/xiaorobotphone/robot/StickyRobotClient.kt)
- [手机入口](https://github.com/AYproject/XIAO-Robot-Lab/blob/91294e55c490b2ed12216e1807dc1ee5c23c75ed/app/src/main/java/com/ayproject/xiaorobotphone/ui/XiaoApp.kt)
- [固件协议](https://github.com/AYproject/XIAO-Robot-Lab/blob/91294e55c490b2ed12216e1807dc1ee5c23c75ed/firmware/robot_firmware/main/sticky_remote.c)

## 知识映射

- [XIAO Robot Lab（Spark）：旧安卓手机与 BLE 机器人底盘](../../wiki/entities/xiao-robot-lab.md)

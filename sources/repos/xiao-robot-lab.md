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


## v1.2.0 迭代记录（2026-12-30 核查）

- **原文：** [官方发布说明](https://github.com/AYproject/XIAO-Robot-Lab/releases/tag/v1.2.0)，固定提交 `13c239eb9e0d22ed77097ee155e7f1678689db1d`。已通读发布说明及版本专属隐私/唤醒文档，阅读变化涉及的源码入口与测试，不声称逐行重新审查全部 Android / ESP-IDF 工程。
- **版本：** [README](https://github.com/AYproject/XIAO-Robot-Lab/blob/13c239eb9e0d22ed77097ee155e7f1678689db1d/README.md)、[构建配置](https://github.com/AYproject/XIAO-Robot-Lab/blob/13c239eb9e0d22ed77097ee155e7f1678689db1d/app/build.gradle.kts)。签名配置由环境或局部 properties 提供，release 禁止 debug；发布 APK 13,064,571 bytes。发布页 SHA256 未独立计算。
- **控制：** [UI](https://github.com/AYproject/XIAO-Robot-Lab/blob/13c239eb9e0d22ed77097ee155e7f1678689db1d/app/src/main/java/com/ayproject/xiaorobotphone/ui/XiaoApp.kt)、[BLE client](https://github.com/AYproject/XIAO-Robot-Lab/blob/13c239eb9e0d22ed77097ee155e7f1678689db1d/app/src/main/java/com/ayproject/xiaorobotphone/robot/StickyRobotClient.kt)、[协议头](https://github.com/AYproject/XIAO-Robot-Lab/blob/13c239eb9e0d22ed77097ee155e7f1678689db1d/firmware/shared_protocol/robot_protocol.h)。持续驱动调用 startContinuousDrive，停止调用 stopContinuousDrive 并递增 epoch，后台调用 onBackground 后断连。9 项 C 原协议头断言通过（两套 lease/heartbeat、最大驱动、frame buffer 和 move/turn 超时），未运行 Android/ESP-IDF 构建、蓝牙、实车。
- **隐私：** [PRIVACY](https://github.com/AYproject/XIAO-Robot-Lab/blob/13c239eb9e0d22ed77097ee155e7f1678689db1d/docs/PRIVACY.md)、[WebSearch](https://github.com/AYproject/XIAO-Robot-Lab/blob/13c239eb9e0d22ed77097ee155e7f1678689db1d/app/src/main/java/com/ayproject/xiaorobotphone/agent/WebSearch.kt)、[PrivacyTest](https://github.com/AYproject/XIAO-Robot-Lab/blob/13c239eb9e0d22ed77097ee155e7f1678689db1d/app/src/test/java/com/ayproject/xiaorobotphone/agent/PrivacyTest.kt)。webContext 对 opt-in、图片、关键词三项门控；诊断日志测试用虚拟文本长度和来源标识。未执行联网检索或读取用户音视频。
- **唤醒：** [WAKE_WORD_KWS](https://github.com/AYproject/XIAO-Robot-Lab/blob/13c239eb9e0d22ed77097ee155e7f1678689db1d/docs/WAKE_WORD_KWS.md)。默认 APK 仍用 SpeechRecognizer，Sherpa 模型和 AAR 不随包发布。
- **验收边界：** [Android CI](https://github.com/AYproject/XIAO-Robot-Lab/blob/13c239eb9e0d22ed77097ee155e7f1678689db1d/.github/workflows/android-ci.yml) 明确构建 debug、跑单测与 lint；[ESP-IDF CI](https://github.com/AYproject/XIAO-Robot-Lab/blob/13c239eb9e0d22ed77097ee155e7f1678689db1d/.github/workflows/firmware-ci.yml) 构建 production profile 并对照 flasher。官方报告不代表独立运行，实际停止距离与无线延迟仍待验证。

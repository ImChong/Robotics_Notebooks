---
type: entity
tags: [quadruped, education, open-source, esp32, arduino]
status: complete
updated: 2026-12-10
project_id: petoi-bittle-opencat
code: https://github.com/PetoiCamp/OpenCat-Quadruped-Robot
original:
  - ../../sources/repos/opencat_quadruped_robot.md
summary: "Petoi Bittle：掌上商业机器人狗，运行开源 OpenCat 框架（BiBoard + ESP32）；框架开源，硬件本身是成品套件而非开源 DIY 设计。"
related:
  - ./quadruped-robot.md
  - ./stanford-doggo-and-pupper.md
  - ./mini-pupper.md
  - ../overview/robot-open-source-wechat-githubstore-18-projects.md
  - ../overview/quadruped-open-source-projects-technology-map.md
sources:
  - ../../sources/repos/opencat_quadruped_robot.md
  - ../../sources/blogs/wechat_githubstore_18_open_source_robot_projects.md
  - ../../sources/blogs/wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md
---

# Petoi Bittle / OpenCat

## 一句话定义

**Petoi Bittle** 是掌上尺寸的商业机器人狗，运行开源 **OpenCat** 框架，仓库 [PetoiCamp/OpenCat-Quadruped-Robot](https://github.com/PetoiCamp/OpenCat-Quadruped-Robot)。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ESP32 | Espressif ESP32 | 常见低成本 Wi-Fi/蓝牙 MCU |
| IDE | Integrated Development Environment | 集成开发环境 |
| DoF | Degrees of Freedom | 自由度 |
| OpenCat | Petoi OpenCat framework | Petoi 开源四足软件框架 |

## 为什么重要

- 软件生态成熟，是「开源软件 + 商业硬件」类四足的代表，和全开源硬件项目形成对照。
- 在微信文章《想进入机器人领域吗？学习这18个开源项目就够了》中排第 **7** 位。

## 核心机制

OpenCat 固件在主循环中读取 MPU6050 姿态、执行跌倒恢复与任务队列调度，结合红外/串口指令将技能帧从 PROGMEM 或 I2C EEPROM 经零偏校准后驱动 PCA9685 舵机；上位机可通过 `serialMaster/ardSerial.py` 下发字符或二进制技能指令。现行 Bittle X / Nybble Q 等新一代硬件已迁移至 `OpenCatEsp32-Quadruped-Robot`。

```mermaid
flowchart LR
    A["编程入口 (Arduino IDE / Python / 图形化)"] --> B["开源 OpenCat 软件框架"]
    B --> C["主控硬件 (NyBoard / BiBoard + ESP32)"]
    C --> D["Bittle 成品套件 (舵机关节 + IMU)"]
    D --> E["动作执行 (行走 / 后空翻 / 自平衡)"]
```

## 工程实践

- 学习重点放在 OpenCat 软件框架；`OpenCat-Quadruped-Robot` 面向 legacy NyBoard 平台，现行 Bittle X 硬件需前往 [OpenCatESP32](https://github.com/PetoiCamp/OpenCatEsp32-Quadruped-Robot)；需要改机械结构时不能指望官方全套硬件开源图纸。
- 串口调试时可结合 `serialMaster/ardSerial.py` 与板载 EEPROM 零偏校准流程验证舵机方向与限位。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Host as "上位机 Python (serialMaster/ardSerial.py)"
    participant Main as "主控固件 (OpenCat.ino)"
    participant IO as "信号与队列 (src/io.h, src/taskQueue.h)"
    participant React as "分发与异常 (src/reaction.h)"
    participant Skill as "技能执行 (src/skill.h, src/motion.h)"
    participant HW as "外设硬件 (MPU6050 / I2C EEPROM / PCA9685)"

    Main->>HW: "setup(): Serial.begin() + Wire.begin() + initRobot()"
    opt 上位机串口/二进制技能下发
        Host->>Main: "serialWriteNumToByte(port, token, var) 发送指令或 'K' 二进制技能帧"
    end

    loop loop() 主循环
        Main->>HW: "readEnvironment() 读取 IMU 姿态"
        Main->>React: "dealWithExceptions() 检测跌倒/异常并触发 'rc' 恢复"
        alt 任务队列非空 (TASK_QUEUE)
            Main->>IO: "tQueue->popTask() 弹出待执行任务"
        else 空闲轮询输入
            Main->>IO: "readSignal() -> read_infrared() / read_serial()"
        end
        Main->>React: "reaction() 按 token 分发"
        alt T_SKILL / T_SKILL_DATA
            React->>Skill: "skill.loadFrame(newCmd) 或写入 I2C EEPROM 后 loadFrameByDataBuffer()"
            Skill->>HW: "从 PROGMEM / I2C EEPROM 读取步态或行为帧"
            React->>Skill: "skill.perform() 执行姿态/步态/行为"
            Skill->>Skill: "transform() -> calibratedPWM() 结合 EEPROM 零偏与 IMU adjust()"
            Skill->>HW: "pwm.writeAngle(i, duty) 驱动 PCA9685 舵机"
        end
        Main->>HW: "lowBattery() 采样 VOLTAGE_DETECTION_PIN 电量"
    end
```

以上调用链依据 `PetoiCamp/OpenCat-Quadruped-Robot`（`main` 分支，面向 NyBoard/ATmega328P）中的 `OpenCat.ino`、`src/io.h`、`src/reaction.h`、`src/skill.h`、`src/motion.h`、`src/taskQueue.h` 与 `serialMaster/ardSerial.py` 整理；现行 BiBoard/ESP32 平台代码位于 [OpenCatESP32](https://github.com/PetoiCamp/OpenCatEsp32-Quadruped-Robot)。

## 局限与风险

- 本页仅基于一篇第三方公众号文章，规格数字可能随版本变化。
- 仓库迁移、分叉和许可证以官方当前状态为准。

## 关联页面

- [quadruped-robot](./quadruped-robot.md)
- [stanford-doggo-and-pupper](./stanford-doggo-and-pupper.md)
- [mini-pupper](./mini-pupper.md)
- [机器人开源项目 18 例（微信 GitHubStore）索引](../overview/robot-open-source-wechat-githubstore-18-projects.md)
- [Locomotion](../tasks/locomotion.md)：Bittle 基于 9 自由度舵机和 OpenCat 步态框架演示四足基础行走、自平衡与特技运动控制。
- [Robot Control System Architecture · 机器人控制系统架构](../methods/robot-control-architecture.md)：OpenCat 框架在 ESP32 主控上组织指令解析、姿态平衡与多舵机关节驱动的嵌入式控制架构。

## 推荐继续阅读

- [OpenCat 仓库](https://github.com/PetoiCamp/OpenCat-Quadruped-Robot)

## 参考来源

- [opencat_quadruped_robot.md](../../sources/repos/opencat_quadruped_robot.md)
- [wechat_githubstore_18_open_source_robot_projects.md](../../sources/blogs/wechat_githubstore_18_open_source_robot_projects.md)

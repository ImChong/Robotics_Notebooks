---
type: entity
project_id: kayra
tags:
  - humanoid
  - open-source
  - 3d-printing
  - community
  - freecad
status: complete
updated: 2026-12-12
code: https://github.com/assadollahi/kayra
related:
  - ../entities/humanoid-robot.md
  - ../entities/open-source-humanoid-hardware.md
  - ../overview/open-source-buildable-humanoids-19-technology-map.md
sources:
  - ../../sources/repos/last500-20261212-0059-kayra.md
  - ../../sources/repos/kayra.md
  - ../../sources/blogs/wechat_githubstore_19_buildable_open_source_humanoids_2026-11-02.md
summary: "Kayra 是 Ramin Assadollahi 发起、由社区演进的易改装 3D 打印开源人形，目标是行走接近人类幼儿速度、手臂能举起玩具，并支持 Arduino、ESP32 等多种控制器。"
original: ../../sources/repos/last500-20261212-0059-kayra.md
---

# Kayra

**Kayra**（[GitHub](https://github.com/assadollahi/kayra)）是 [GitHubStore《19 款能自己造的开源人形机器人》](https://mp.weixin.qq.com/s/UUwUAcKdVrlo-N60Oar3Xg) 的第 5 项，文章标价 价格未确认。

## 一句话定义

**Kayra 是 Ramin Assadollahi 发起、由社区演进的易改装 3D 打印开源人形，目标是行走接近人类幼儿速度、手臂能举起玩具，并支持 Arduino、ESP32 等多种控制器。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MicroPython | MicroPython | 面向微控制器的 Python 实现 |

## 为什么重要

- 属于文章按成本从低到高排列的「能自己造」清单；横向对比见 [能自己造的开源人形机器人 19 款：按成本与形态排序的阅读坐标](../overview/open-source-buildable-humanoids-19-technology-map.md)。
- 价格为文章标价（价格未确认），入库日未核实。

## 核心信息

| 项 | 内容 |
|----|------|
| **链接** | [GitHub](https://github.com/assadollahi/kayra) |
| **许可（核查）** | BSD-3-Clause（LICENSE 文件） |
| **最近提交** | 2026-09-13 |

## 文章说法核对

- **文章：** 文章称使用 FreeCAD 设计、低成本、易修改、可步行，含设计文件、打印指南、接线图与仿真环境，强调「社区共同进化」。
- **README / 核查：** README 列出目标：行走接近幼儿、手臂能举起至少一个玩具、搭好即可行走/抓取动作、易充电换电、多种控制器（Arduino、ESP-32 等）、可选 PS2/8Bitdo 遥控、可连接主机做机器学习/视觉、舵机可替换、模块化、易打印易装配（理想情况无需焊接）、软件用主机 Python + 控制器 MicroPython。
- **差异与保留：** 「仿真环境」「FreeCAD」等为文章表述，已读 README 段落未见；以仓库当前内容为准。

## 源码运行时序图

入口：主机端 `python software/host/interactiveServo.py`（Linux PC，curses 界面）；机器人端 `software/robot/body/usbServosCluster.py`（在 Pimoroni Servo 2040 上运行，重命名为 `main.py` 可自启动）。仓库的主要产物是 CAD/STL/MuJoCo 模型与这套舵机示教软件，不含行走控制器。

```mermaid
sequenceDiagram
    participant Op as 操作者
    participant Host as host/interactiveServo.py<br/>controlUI / sendCommand
    participant Map as servoMapLib.loadServoMap<br/>（servoMap.json）
    participant Ser as USB 串口 115200
    participant Ctl as robot/body/usbServosCluster.py<br/>（Servo 2040, MicroPython）
    participant Srv as ServoCluster（18 路舵机）

    Ctl->>Ctl: 上电依次读 servoMap.json / servoConfig.json / servoControl.json（LED2/0/1 绿或红）
    alt operationMode == untethered
        loop 主循环
            Ctl->>Host: sendIMUToHost（print 航向/横滚/俯仰）
            Op->>Ctl: 短按 USER 键
            Ctl->>Srv: 按 animationToPlay 逐姿态 setAllServos 插值
            Op->>Ctl: 长按（计数 >10）→ 写 servoConfig 改为 tethered
        end
    else operationMode == tethered
        Host->>Map: 加载关节名与限位
        Host->>Ser: serial.Serial(port, 115200)
        loop 每 0.1 s
            Ctl->>Host: sendIMUToHost
            Op->>Host: 键盘调节舵机 / 存姿态 / 编动画
            Host->>Host: servoMap.clamp / clampAll 软限位
            Host->>Ser: sendCommand("sss"/"sas"/"snp"/"ssa"/"psa"/"tua"/"som" ...)
            Ser->>Ctl: uselect + sys.stdin.readline 解析命令
            Ctl->>Srv: setSingleServo / setAllServos 插值输出
            Ctl->>Ctl: snp 存入 poseDictionary；ssa 后 writeControl 写 servoControl.json
        end
    end
```

图依据：assadollahi/kayra@100f3b7，读过 `README.md`、`software/README.md`、`software/host/README.md`、`software/host/interactiveServo.py`（函数定义与命令发送部分）、`software/robot/body/usbServosCluster.py`（启动加载与两种模式主循环）、`mujoco/readme.md`。

## 核心机制

作者把步速接近幼童、举玩具列为设计目标，不是测得的速度或承载；Arduino、ESP32 和主机承担不同角色。

## 工程实践：复核边界

组装及驱动前应核对换用舵机后机械与供电额定值；未执行，也不把视频当定量评估。

## 局限与风险

组装及驱动前应核对换用舵机后机械与供电额定值；未执行，也不把视频当定量评估。

## 关联页面

- [腿足运动控制](../tasks/locomotion.md) — 延伸阅读，理解腿足移动任务。
- [人形运动控制](../tasks/humanoid-locomotion.md) — 延伸阅读，理解全身运动任务。
- [humanoid-robot](../entities/humanoid-robot.md)
- [open-source-humanoid-hardware](../entities/open-source-humanoid-hardware.md)
- [open-source-buildable-humanoids-19-technology-map](../overview/open-source-buildable-humanoids-19-technology-map.md)

## 参考来源

- [一手原文核对](../../sources/repos/last500-20261212-0059-kayra.md)：作者把步速接近幼童、举玩具列为设计目标，不是测得的速度或承载；Arduino、ESP32 和主机承担不同角色。

- [kayra.md](../../sources/repos/kayra.md)
- [wechat_githubstore_19_buildable_open_source_humanoids_2026-11-02.md](../../sources/blogs/wechat_githubstore_19_buildable_open_source_humanoids_2026-11-02.md)
- [原文（微信公众号）](https://mp.weixin.qq.com/s/UUwUAcKdVrlo-N60Oar3Xg)
- 源码核对（2026-11-02）：assadollahi/kayra@100f3b7，读过 README.md、software/README.md、software/host/README.md、software/host/interactiveServo.py、software/robot/body/usbServosCluster.py、mujoco/readme.md；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [来源原文](https://github.com/assadollahi/kayra/blob/100f3b7b447109989253179a5547fc84471deaa4/README.md)

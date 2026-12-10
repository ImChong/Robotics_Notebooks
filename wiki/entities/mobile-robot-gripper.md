---
type: entity
project_id: mobile-robot-gripper
code: https://github.com/jielirousui/mobile-robot-gripper
tags: [hardware, gripper, manipulation]
status: complete
updated: 2026-12-09
summary: "工创赛多形状物体搬运原型，将麦克纳姆轮底盘、三自由度机械臂、可换支撑的齿轮夹爪与 STM32/RK3588 控制集成，公开 CAD、演示和控制工程归档。"
related:
  - ../tasks/manipulation.md
  - ../overview/humanoid-hardware-101-sensing-end-effectors.md
original:
  - ../../sources/repos/jielirousui-mobile-robot-gripper.md
sources:
  - ../../sources/repos/jielirousui-mobile-robot-gripper.md
---

# 工创赛多形状物体搬运机器人｜Mobile Robot for Multi-Shape Object Handling

## 一句话定义

为固定赛场搬运流程设计的移动操作原型：保留夹爪驱动，换用不同支撑件适应物体的形状与接触位置。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| CAD | Computer-Aided Design | 机械设计和装配文件 |
| STEP | Standard for the Exchange of Product Model Data | 可跨 CAD 工具查看的几何交换格式 |
| UART | Universal Asynchronous Receiver-Transmitter | 视觉板和电控板传递指令、检测结果的串口接口 |

## 为什么重要

这个原型展示[机器人操作](../tasks/manipulation.md)里的一个低成本设计取舍：对于有限物体族，先在机械侧改变支撑和接触，而非首先增加执行器或学习策略。对照[感知与末端执行器选型](../overview/humanoid-hardware-101-sensing-end-effectors.md)时，可把机构可换性、视觉标定和整车控制分别验收。

## 核心机制与流程

麦克纳姆轮底盘加摆臂悬挂负责整车移动，机械臂调整夹爪位置。齿轮驱动夹爪搭配可换支撑；实车调试以前用打印件检查装配间隙、打印收缩和机构干涉。视觉板根据电控请求检测转盘或工位，STM32 用返回的对位信息与预设任务状态控制执行。

```mermaid
flowchart LR
  A[确定物体与接触几何] --> B[选用支撑模块并验证间隙]
  B --> C[装配底盘机械臂和夹爪]
  C --> D[校准相机并验证串口]
  D --> E[分段验证对位和抓取]
  E --> F[整车运行搬运流程]
```

## 工程实践

### 源码运行时序图

依据 [固定提交的交接指南和控制 ZIP](https://github.com/jielirousui/mobile-robot-gripper/tree/410c30e11761315b38d035ef5d22da5971b05021) 核对。图示为转盘抓取的部分路径，不展开所有比赛分段。

```mermaid
sequenceDiagram
  participant U as thread_user.c PathWrite
  participant M as competition_mission.c
  participant V as RK3588 main.py
  participant G as 夹爪伺服反馈
  U->>M: 调用 CompetitionMission_Run
  M->>M: 等待起始区选择
  M->>V: 串口启动转盘检测
  loop 对位时核对新帧
    V->>V: 轮询串口模式命令与相机画面
    V-->>M: 返回转盘检测结果
    M->>M: 检查快照时间和模式并对位
  end
  M->>V: 停止该识别模式
  M->>G: 执行 grip 并读取位置和负载
  G-->>M: 夹爪反馈供当前阶段判断
```

预览装配先看底盘 STEP，编辑原生模型用 SolidWorks 总装，核对外部零件引用和实车版本。如果接手视觉板，先备份标定并单独验证画面，再按交接指南核对串口；不要用仓库默认像素坐标替代实车标定。电控项目使用 STM32F407VET6 与 RT-Thread，构建需 Keil µVision 与器件包。

## 结果与局限

仓库展示并记录了原型集成，维护者报告团队获省赛二等奖；没有公开量化负载、跨场景成功率或导航指标。CAD 索引说明外部引用未在 CAD 内全面验证；公开可访问不表示根目录有统一再分发许可。本次只核对文档、源码和归档结构，未构建固件、驱动真机或量测夹具。

## 关联页面与推荐继续阅读

- [机器人操作](../tasks/manipulation.md)
- [感知与末端执行器选型](../overview/humanoid-hardware-101-sensing-end-effectors.md)

## 参考来源

- [官方资料核对记录](../../sources/repos/jielirousui-mobile-robot-gripper.md) · [维护者仓库](https://github.com/jielirousui/mobile-robot-gripper)

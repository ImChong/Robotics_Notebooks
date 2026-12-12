---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/flexiv_tdk.md
summary: "TDK 提供主从机械臂的透明遥操作接口；本页仅覆盖厂商的局域网笛卡尔示例。"
institutions:
  - flexiv
original:
  - ../../sources/repos/flexiv_tdk.md
---

# Flexiv Teleoperation Development Kit｜非夕遥操作开发包

## 一句话定义

TDK 提供主从机械臂的透明遥操作接口；本页仅覆盖厂商的局域网笛卡尔示例。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| TDK | Teleoperation Development Kit | 遥操作开发包 |
| LAN | Local Area Network | 局域网 |
| TCP | Tool Center Point | 末端工具中心点 |

## 为什么重要

这是实时遥操作软件入口，不是采集完成的示范数据集。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第五层** 分组。

## 核心原理

示例区分主端与从端并处理笛卡尔运动/力反馈，具体设备控制通过厂商库完成。 入口根据序列号配对机器人，创建 TransparentCartesianTeleopLAN 并开始遥操作；控制台线程与可选脚踏数字输入线程控制 Engage，退出时停止会话。

| 字段 | 内容 |
|------|------|
| 机构 | 非夕科技 |
| 类别 | 数据集/Benchmark |
| 官方组织 | https://github.com/flexivrobotics |

## 工程实践

先核对设备、网络、末端坐标与角色配置；示例参数不自动适配另一种臂长或工具。

固定 [源码快照](https://github.com/flexivrobotics/flexiv_tdk/tree/772543f7678f55e8005f0559ac0d559e04d98de9) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

示例不证明公网延迟下的稳定性，也不包含可直接用于策略训练的示范数据。

许可：根目录 Apache-2.0，不推定厂商预编译库的内部实现已公开。 本次仅静态核对。

## 源码运行时序图

入口（LAN 双机遥操作，主臂与从臂序列号以 `-l` 与 `-f` 传入，`-D` 启用数字输入线程）：`python3 example_py/transparent_cartesian_teleop_lan.py -l 主臂序列号 -f 从臂序列号 -D`

```mermaid
sequenceDiagram
    autonumber
    participant OP as 操作者 键盘与数字输入
    participant M as main 主线程
    participant CT as console_task 线程
    participant DT as 数字输入线程 read_digital_input_task 仅 -D
    participant TL as flexivtdk TransparentCartesianTeleopLAN 闭源库
    M->>M: parse_args() 解析 leader_sn、follower_sn、-D
    M->>TL: TransparentCartesianTeleopLAN(robot_pairs 列表)
    M->>TL: Init()
    M->>TL: Start()
    M->>CT: threading.Thread(console_task).start()
    opt 指定 -D
        M->>DT: threading.Thread(read_digital_input_task).start()
    end
    loop 直到 _stop_event 置位
        CT->>OP: input() 读取一条命令
        CT->>CT: TeleoperationController.handle_command 查命令表
        alt 轴锁命令 x y z q w e X Y Z Q W E
            CT->>TL: SetAxisLockCmd(index, ARM_1, cmd)
        else 力反馈比例 t T c
            CT->>TL: SetWrenchFeedbackScalingFactor(index, ARM_1, factor)
        else 零空间姿态 i I o O
            CT->>TL: SetLeaderNullSpacePosture 或 SetFollowerNullSpacePosture
        else 最大接触力矩 p
            CT->>TL: SetFollowerMaxContactWrench(index, ARM_1, wrench)
        else 启停 r R b B
            CT->>TL: Engage(index, ARM_1, true 或 false) 或 Stop 或 Start
        end
    end
    loop 每 10 ms, 直到 _stop_event 置位
        DT->>TL: digital_inputs(idx) 返回 leader 与 follower 输入
        DT->>TL: Engage(idx, ARM_1, leader_di 首个端口)
    end
    CT-->>M: 控制台线程退出, 置位 _stop_event
    M->>TL: Stop() (finally 中再次确保停止)
    Note over TL: 主从机器人之间的通信与力反馈在闭源库内部完成, 未展开
```

图依据：flexivrobotics/flexiv_tdk@772543f，README.md、example_py/transparent_cartesian_teleop_lan.py。库内部（lib/ 下预编译静态库）闭源，未运行代码。

## 关联页面

- [模仿学习](../methods/imitation-learning.md) — 延伸阅读，理解示范数据如何用于策略训练。
- [机器人操作](../tasks/manipulation.md) — 延伸阅读，理解操作任务与工具接口。
- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

## 参考来源

- [flexiv_tdk 源码归档](../../sources/repos/flexiv_tdk.md)（<https://github.com/flexivrobotics/flexiv_tdk>）

- 本轮固定源码、核对范围与边界见上方原始归档。

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [非夕科技 官方组织](https://github.com/flexivrobotics)

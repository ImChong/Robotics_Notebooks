---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
project_id: cn-os-wujihandpy
code: https://github.com/wuji-technology/wujihandpy
original:
  - ../../sources/repos/wujihandpy.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/wujihandpy.md
summary: "Wuji Hand C++ SDK 的 Python 绑定，支持设备与关节状态访问、成批读写和位置控制。"
institutions:
  - wuji-robotics
---

# wujihandpy：舞肌灵巧手 Python SDK

## 一句话定义

**[wujihandpy](https://github.com/wuji-technology/wujihandpy/tree/468e169a82b97800dd3fad3ebbc02162138a4ff7)**：Wuji Hand C++ SDK 的 Python 绑定，支持设备与关节状态访问、成批读写和位置控制。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第三层** 分组。
- 与 [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) 同源策展；本页为 **独立详情节点**，便于从公司清单跳到机制与入口说明。

## 核心原理

直接 Python 调用不经过 ROS；上层向控制器交 5×4 关节位置目标。LowPass 在兼容固件下写固件截止频率并返回兼容控制器，否则由主机建立软件滤波控制器。

## 工程实践

- 先检查权限、左右手和 5×4 的关节次序。示例在退出路径里失能关节；这不等于急停或对任意断电故障的保证。
- 示例以 100 Hz 为名义目标更新频率，包含打印和 sleep；软件滤波分支使用 500 Hz PDO 循环。区分 Python 调用频率、设备更新频率、传输时延和真实关节响应。

## 局限与风险

- 示例读 effort limit 并以 A 注释，输出是 effort 相对限值的比值，不能直译为末端力或已标定关节力矩。
- 这里只核对固定源码，没有连接设备、测量 USB 循环或确认所有固件都走相同路径。

## 源码运行时序图

入口：`example/joint/3.realtime.py`；下图只描述固定提交的关节示例。

```mermaid
sequenceDiagram
    participant E as example/joint/3.realtime.py
    participant W as Python Hand 与 controller 绑定
    participant H as wujihandcpp Hand
    participant P as wujihandcpp Handler PDO
    E->>W: 构造 Hand，进入 run 后使能关节
    E->>W: 打开双向 realtime_controller 与 LowPass
    W->>H: 选择 LowPass 实现
    alt 支持固件滤波
        H->>H: 写滤波截止频率并返回兼容控制器
    else 主机软件滤波
        H->>P: 配置并挂接 PDO 控制器
        P->>P: 软件路径以 500 Hz 计算滤波输出并发异步 PDO
    end
    loop 示例名义 100 Hz 上层周期
        E->>W: 设定 5×4 关节目标
        E->>W: 读取实际位置和 effort
        E->>E: 计算位置差与 effort 占限值百分比
    end
    E->>W: finally 写入关节失能
```

图依据：[wuji-technology/wujihandpy@468e169a](https://github.com/wuji-technology/wujihandpy/tree/468e169a82b97800dd3fad3ebbc02162138a4ff7)。完整 README 和根 LICENSE、关节实时操作示例、Python 绑定关键路径和 C++ 的 LowPass 分支与软件 PDO 循环；未核验 USB transport 或触觉采集链。 未运行代码。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人操作](../tasks/manipulation.md)：了解物体抓取与操作任务。
- [机器人操作系统与末端执行器](../methods/robotic-manipulation-systems.md)：了解机械臂、末端与控制接口。

## 参考来源

- [官方仓库固定提交 `468e169a`](https://github.com/wuji-technology/wujihandpy/tree/468e169a82b97800dd3fad3ebbc02162138a4ff7)。固定提交根 LICENSE 为 MIT；其他组件应按各自许可证核对。
- [wujihandpy 源码归档](../../sources/repos/wujihandpy.md)（<https://github.com/wuji-technology/wujihandpy>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [舞肌科技 官方组织](https://github.com/wuji-technology)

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
  - ../../sources/repos/fourier-grx-client.md
original:
  - ../../sources/repos/fourier-grx-client.md
summary: "傅利叶智能 开源项目 fourier-grx-client（SDK/驱动）：官方 SDK：真机控制与状态读取的统一接入层…"
institutions:
  - fourier
---

# Fourier GRX Client｜傅利叶 GRx 客户端

## 一句话定义

客户端结合同步调用与订阅，提供与 GRx 运行服务的接口；需要将目标、反馈与机器人的当前控制模式分开。

## 英文缩写速查

SDK（Software Development Kit）：软件开发工具包。

## 为什么重要

在把硬件引入系统之前，先用厂商示例区分设备端、接口端和应用端的问题。

## 核心原理

固定版本下的接口行为应与输入、输出及实际验证范围一起阅读。

## 工程实践

从 `pyproject.toml` 确认依赖，从 `src/fourier_grx_client/client.py` 核对初始化和连接参数。读状态后再发示例目标；用实际反馈检查是否执行。

## 局限与风险

源码静态核对不证明实机控制频率、闭环时延或异常断连行为。 本次为源码静态核对，未运行仿真或连接实机。

## 源码运行时序图

入口：`from fourier_grx_client import RobotClient`（库，无独立 CLI；示例脚本 `examples/move/movej.py`，需先在机器人上运行 `fourier-grx` 服务端，服务端不在本仓库内）

```mermaid
sequenceDiagram
    participant U as 用户脚本 examples/move/movej.py
    participant C as RobotClient (client.py)
    participant Z as ZenohSession (zenoh_utils.py)
    participant S as grx 服务端 (fourier-grx，另一仓库/PyPI)
    U->>C: RobotClient(namespace, server_ip)
    C->>C: _retrieve_namespace() 未传 namespace 时读 GRX_ROBOT_ID 或 ~/.fourier/robot_id.yaml
    C->>Z: super().__init__(prefix, zenoh_config) 连接 tcp/server_ip:7447
    C->>Z: liveness_check() → _call_service_wait("robot/info")
    Z->>S: session.get(prefix/robot/info)
    S-->>C: 机器人信息（超时则抛 FourierConnectionError）
    C->>S: declare_subscriber imu/* joint/* base/*
    C->>S: declare_publisher control/joints/position|velocity|effort|current、control/impedance
    S-->>C: 状态 sample → _state_callback 更新 _states
    U->>C: enable()
    C->>S: get control/enable，值 "ON"
    U->>C: movej(sides, target_positions)
    C->>S: get control/movej（轨迹规划在服务端）
    S-->>C: traj
    loop 逐步回放轨迹（间隔 ctrl_dt=1/200 s）
        C->>S: _publish("position", dest_pos) 到 control/joints/position
    end
    U->>C: close()
    C->>C: abort() 置位 _abort_event，_update_pos()
    C->>Z: close() 撤销订阅/发布并 session.close()
```

图依据：FFTAI/fourier-grx-client@94b14a1，读过 README.md、pyproject.toml、src/fourier_grx_client/client.py、src/fourier_grx_client/zenoh_utils.py、examples/move/movej.py。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解命令、状态与执行接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照 SDK、通信与驱动接入。

## 参考来源

- [fourier-grx-client 源码归档](../../sources/repos/fourier-grx-client.md)（<https://github.com/FFTAI/fourier-grx-client>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 源码核对（2026-11-02）：FFTAI/fourier-grx-client@94b14a1，读过 README.md、pyproject.toml、src/fourier_grx_client/client.py、src/fourier_grx_client/zenoh_utils.py、examples/move/movej.py；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [傅利叶智能 官方组织](https://github.com/FFTAI)

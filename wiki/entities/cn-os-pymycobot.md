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
  - ../../sources/repos/pymycobot.md
summary: "通过按机型区分的 Python 类把位置和状态接口转换为厂商机器人通信帧。"
institutions:
  - elephant-robotics
original:
  - ../../sources/repos/pymycobot.md
---

# pymycobot｜大象机器人 Python API

## 一句话定义

通过按机型区分的 Python 类把位置和状态接口转换为厂商机器人通信帧。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| API | Application Programming Interface | 按机器人型号定义的 Python 接口 |
| TCP | Transmission Control Protocol | 网络版封装的传输协议 |
| USB | Universal Serial Bus | 常用主机串口适配接口 |

## 为什么重要

不同本体、固件和传输方法的应答契约不能由类名相似判断。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第五层** 分组。

## 核心原理

以 MyCobot280 串口为例，共用命令层生成帧，串口类发送后等待应答，再解析关节数据。

| 字段 | 内容 |
|------|------|
| 机构 | 大象机器人 |
| 类别 | 工程与工具 |
| 官方组织 | https://github.com/elephantrobotics |

## 工程实践

先检查机型类、固件、端口和超时，再以状态回读取证；网络封装不等价于无丢包的串口。

固定 [源码快照](https://github.com/elephantrobotics/pymycobot/tree/44d7fb1c34e1d6c3924ec86617e8f9637f449074) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

Python 客户端不提供固件闭环实现；串口应答或没有异常不代表工艺动作达标。

许可：根目录 MIT；不代表机械臂固件也使用 MIT。 本次仅静态核对。

## 关联页面

- [机器人操作](../tasks/manipulation.md) — 延伸阅读，理解操作任务与工具接口。
- [双臂操作](../tasks/bimanual-manipulation.md) — 延伸阅读，理解双臂协调。
- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

## 源码运行时序图

入口：用户脚本中实例化 `MyCobot280("/dev/ttyUSB0", "115200")`（串口）或 `MyCobot280Socket(ip, 9000)`（网络），再调用 `get_angles()` 等接口。下图以 `get_angles()` 为例，两条通道共用同一组命令生成与解析逻辑。

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户脚本
    participant M as MyCobot280（mycobot280.py）
    participant S as MyCobot280Socket（mycobot280socket.py）
    participant G as CommandGenerator.get_angles（generate.py）
    participant DP as DataProcessor（common.py：_mesg / _flatten / _process_received）
    participant SER as pyserial Serial（串口）
    participant SK as socket（TCP）
    participant HW as 机械臂固件
    U->>M: MyCobot280(port, baudrate)，内部 serial.Serial().open()
    U->>S: MyCobot280Socket(ip, netport)，内部 connect_socket()
    U->>M: get_angles()
    M->>G: get_angles() → _mesg(ProtocolCode.GET_ANGLES, has_reply=True)
    G->>DP: DataProcessor._mesg(genre, *args, has_reply, _async) 组帧
    DP-->>M: real_command，has_reply，_async
    alt 串口通道
        M->>M: thread_lock 为真时持有 self.lock，调用 _res
        loop 最多 3 次，直到收到非空回包
            M->>SER: _write(_flatten(real_command)) → serial.write
            M->>SER: _read(genre) → inWaiting / read
        end
        M->>DP: _process_received(data, genre)
        DP-->>U: 角度列表
    else 网络通道
        U->>S: get_angles() 经 _mesg 组帧（同上）
        S->>SK: _write(_flatten(real_command), "socket") → sock.sendall
        S->>SK: _read(genre, method="socket") → sock.recv(1024)
        S->>S: 校验回包 data[3] 与 genre 一致，失败则重试
        S-->>U: 角度列表
    end
    Note over M,HW: 由 pymycobot 经串口 / 网络把协议帧发给机械臂固件，固件内部逻辑不在仓库内
```

图依据：elephantrobotics/pymycobot@44d7fb1，读过 `README.md`、`pymycobot/__init__.py`、`pymycobot/mycobot.py`、`pymycobot/mycobot280.py`、`pymycobot/mycobot280socket.py`、`pymycobot/mycobotsocket.py`（部分）、`pymycobot/generate.py`（部分）、`pymycobot/common.py`（部分）；未运行代码。

## 参考来源

- [pymycobot 源码归档](../../sources/repos/pymycobot.md)（<https://github.com/elephantrobotics/pymycobot>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 本轮固定源码、核对范围与边界见上方原始归档。

## 推荐继续阅读

- [大象机器人 官方组织](https://github.com/elephantrobotics)

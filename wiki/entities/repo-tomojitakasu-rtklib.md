---
type: entity
status: complete
project_id: repo-tomojitakasu-rtklib
updated: '2026-12-10'
tags:
- repo
- github
summary: tomojitakasu/RTKLIB 的独立仓库级详情；梳理 ANSI C GNSS 定位核心库、rtkrcv/rnx2rtkp 控制台工具与 Windows VCL GUI 工具架构及 BSD-2-Clause 授权说明。
code: https://github.com/tomojitakasu/RTKLIB
repository_owner: tomojitakasu
original:
- ../../sources/repos/repo-tomojitakasu-rtklib.md
sources:
- ../../sources/repos/repo-tomojitakasu-rtklib.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# RTKLIB 仓库详情 | tomojitakasu/RTKLIB

## 一句话定义

`tomojitakasu/RTKLIB` 是面向标准及精密 GNSS 定位（RTK、PPP、DGPS 与单点定位）的开源 C 语言核心程序库及实时/事后定位应用套件。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| RTK | Real-Time Kinematic | 实时动态载波相位差分定位，RTKLIB 的核心高精度定位模式 |
| PPP | Precise Point Positioning | 精密单点定位，结合 SP3 精密星历与 CLK 钟差实现单站分米/厘米级解算 |
| RINEX | Receiver Independent Exchange Format | 通用 GNSS 观测与星历数据交换格式，`rnx2rtkp` 与 `convbin` 的核心输入输出 |
| NTRIP | Networked Transport of RTCM via Internet Protocol | 通过网络传输 RTCM 差分改正数的主流协议，受 `rtkrcv` 与 `strsvr` 原生支持 |

## 为什么重要

在室外移动机器人、无人车与航测数据集构建（如 GVINS-Dataset 真值后处理或组合导航基线对比）中，RTKLIB 长期扮演着 GNSS 原始观测解码、RTCM 差分传输、整周模糊度解算（AR）以及高精度真值轨迹事后生成的核心基础工具，也是大量嵌入式与 ROS GNSS 驱动的底层算法参考。

## 核心机制与资料入口

仓库默认分支为 `master`（主说明文件为根目录 `readme.txt`），体系上划分为可移植 C 核心库与两类应用：

1. **ANSI C 核心库（`src/` 与 `src/rcv/`）**：
   - 采用 C89 标准编写，内部通过 `-DWIN32`（winsock / Win32 线程）或 POSIX socket + `pthread` 实现跨平台通信与并发，并可选 `-DLAPACK` / `-DMKL` 加速矩阵计算。
   - 覆盖星历与钟差解算、对流层/电离层/地球潮汐/天线相位中心改正模型、坐标转换、整周模糊度固定（`rtkpos.c`）、RTK 实时服务调度（`rtksvr.c`）及 u-blox、NovAtel、SkyTraq、JAVAD 等接收机原始协议解码（`src/rcv/`）。
2. **跨平台命令行工具（CUI APs，ANSI C）**：
   - `app/rtkrcv/rtkrcv.c`：实时定位控制台服务（对应 GUI 版 `RTKNAVI`），读取 `.conf` 配置初始化 `rtksvr_t` 与监测端口，通过 `startsvr()` 启动多线程实时流解算，并提供交互式 telnet/串口命令行终端 `cmdshell()`。
   - `app/rnx2rtkp/rnx2rtkp.c`：事后定位解算 CLI（对应 GUI 版 `RTKPOST`），解析配置文件与命令行参数（模式 `0..7`、频率数、高度角截止、模糊度阈值及输出格式 LLH/XYZ/ENU/NMEA），调用 `postpos()` 读取多份 RINEX OBS/NAV/SP3 文件并输出结果。
   - 另包含格式转换 `convbin`、数据流转发 `str2str` 与 KML 转换 `pos2kml`。
3. **Windows 桌面应用套件（GUI APs，C++ / VCL）**：
   - 包括启动器 `rtklaunch`（`app/rtklaunch/launchmain.cpp`）、`rtknavi`、`rtkpost`、`rtkplot`、`rtkconv`、`strsvr`、`rtkget` 与 `srctblbrows`，基于 Embarcadero/Borland VCL 构建（不适用于 Linux 原生编译）。

### 构建与定位流程

```mermaid
flowchart LR
    A["观测数据流 / 文件 (RTCM / 串口 / NTRIP / RINEX)"] --> B["src/ 核心解码与定位模型 (rtkpos / rtksvr)"]
    B --> C["实时解算入口: app/rtkrcv (gcc + pthread)"]
    B --> D["事后解算入口: app/rnx2rtkp (postpos)"]
    B --> E["Windows VCL GUI (RTKNAVI / RTKPOST / RTKPLOT)"]
    C --> F["输出 LLH / ECEF XYZ / ENU / NMEA 解"]
    D --> F
```

## 源码运行时序图

以下展示实时节点 `app/rtkrcv/rtkrcv.c` 与事后解算工具 `app/rnx2rtkp/rnx2rtkp.c` 的主流程调用：

```mermaid
sequenceDiagram
    autonumber
    participant User as "用户 / CLI"
    participant RtkRcv as "rtkrcv.c (main)"
    participant Svr as "rtksvr_t (rtksvr.c)"
    participant Rnx2Rtkp as "rnx2rtkp.c (main)"
    participant Post as "postpos() (src/)"

    User->>RtkRcv: 运行 rtkrcv [-s] [-o rtkrcv.conf]
    RtkRcv->>Svr: rtksvrinit(&svr) & loadopts()/getsysopts()
    RtkRcv->>Svr: readnav() 加载星历并 startsvr() 启动流线程
    loop 交互控制台 (while !intflg)
        User->>RtkRcv: login() & cmdshell() 查询 status/solution/observ
    end
    RtkRcv->>Svr: stopsvr() & savenav() 保存星历后退出

    User->>Rnx2Rtkp: 运行 rnx2rtkp [-k conf] [-p mode] obs nav ...
    Rnx2Rtkp->>Rnx2Rtkp: 解析 prcopt / solopt 与起止历元 ts/te
    Rnx2Rtkp->>Post: 调用 postpos(ts, te, ..., &prcopt, &solopt, infile, outfile)
    Post-->>User: 写出定位解轨迹文件或标准输出
```

> 图依据：`readme.txt`、`app/rtkrcv/rtkrcv.c`、`app/rnx2rtkp/rnx2rtkp.c` 与 `app/rtklaunch/launchmain.cpp` 源码。

## 工程实践

- **Linux 仅构建 CUI 工具与核心库**：Windows GUI 模块依赖 Embarcadero VCL 与 `vcl.h`，Linux/macOS 环境下应直接进入 `app/<cui_app>/gcc/`（如 `app/rnx2rtkp/gcc/makefile`）或 `lib/` 目录使用 `make` 编译 CUI 工具与静态库。
- **许可条款核实（重要）**：GitHub 仓库元数据未自动识别许可证（显示为未指定），但 `readme.txt` 明确声明自 ver.2.4.2 起采用 **BSD 2-Clause** 协议（早期 <=2.4.1 版本为 GPLv3），允许商业与非商业产品集成，仅 Windows 预编译包附带的第三方组件仍遵循其原授权。

## 局限

本文档是对上游提交 `71db0ffa0d` 的静态源码与 `readme.txt` 核对，并非定位精度评测或编译验证报告。未在本地执行 `app/*/gcc/makefile` 编译，也未对特定接收机（如 u-blox ZED-F9P 或双频多系统观测值，部分社区需求常配合 RTKLIB demo5 分支）做静态/动态解算验证。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/tomojitakasu/RTKLIB)
- [核对的 readme.txt](https://github.com/tomojitakasu/RTKLIB/blob/71db0ffa0d9735697c6adfd06fdf766d0e5ce807/readme.txt)
- [实时控制台源码 rtkrcv.c](https://github.com/tomojitakasu/RTKLIB/blob/71db0ffa0d9735697c6adfd06fdf766d0e5ce807/app/rtkrcv/rtkrcv.c)
- [事后解算源码 rnx2rtkp.c](https://github.com/tomojitakasu/RTKLIB/blob/71db0ffa0d9735697c6adfd06fdf766d0e5ce807/app/rnx2rtkp/rnx2rtkp.c)
- [档案与版本信息](../../sources/repos/repo-tomojitakasu-rtklib.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)

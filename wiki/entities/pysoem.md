---
type: entity
project_id: pysoem
code: https://github.com/bnjmnp/pysoem
tags: [ethercat, fieldbus, open-source, binding, embedded, realtime]
status: complete
updated: 2026-12-10
related:
  - ./soem.md
  - ./soem-qt.md
  - ../concepts/ethercat-protocol.md
  - ../overview/ethercat-opensource-libs-wechat.md
sources:
  - ../../sources/repos/pysoem.md
  - ../../sources/blogs/wechat_ethercat_opensource_libs_qt_adventure.md
  - ../../sources/raw/wechat_ethercat_opensource_libs_qt_adventure_2026-10-14.md
original: ../../sources/repos/pysoem.md
summary: "pysoem：SOEM 的 Python 绑定，用于快速脚本化调试 EtherCAT 网络。"
---

# pysoem

## 一句话定义

SOEM 的 Python 绑定，用于快速脚本化调试 EtherCAT 网络。（分类：EtherCAT 语言绑定/封装；语言/形态：Python（绑定 SOEM））

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CoE | CANopen over EtherCAT | 最常用的 EtherCAT 应用层协议 |
| EtherCAT | Ethernet for Control Automation Technology | 工业以太网现场总线 |
| ESC | EtherCAT Slave Controller | 从站硬件芯片（如 ET1100 / LAN9252 / ET1815） |

## 为什么重要

- 在 [EtherCAT 开源库清单](../overview/ethercat-opensource-libs-wechat.md) 中属于「语言绑定/封装」一栏，是机器人关节总线工具链的一环。
- 上位机脚本里扫描从站、读写 PDO/SDO 做联调；不适合硬实时周期环。

## 核心原理

- **技术实现（经官方仓与 PyPI 核实）：** `bnjmnp/pysoem`（PyPI `pysoem` 1.1.14）是围绕 [SOEM](./soem.md) 的 **Cython** 封装，提供 Python 接口调用输入/输出过程数据（PDO）、SDO、EEPROM 与 FoE 读写；EoE 在仓库 `README.rst` 中仍列为待办（Todo）。

### 架构流程图

```mermaid
flowchart LR
  PY["Python 上位机脚本\n扫描从站 · 读写 PDO / SDO（非硬实时）"] --> BIND["pysoem\nSOEM Python 绑定层"]
  BIND --> SOEM["SOEM 用户态 C 主站\nraw socket（需 root / CAP_NET_RAW）"]
  SOEM --> BUS["EtherCAT 从站网络\nCoE / ESC 节点"]
```

## 工程实践

- 适用场景：上位机脚本里扫描从站、读写 PDO/SDO/EEPROM/FoE 做快速验证与系统测试；`README.rst` 明确提示实时应用需特殊考量，不适合硬实时周期环。
- 官方地址：<https://github.com/bnjmnp/pysoem>（PyPI `pysoem` 1.1.14；文档 <https://pysoem.readthedocs.io>）。
- 协议背景见 [EtherCAT 协议基础](../concepts/ethercat-protocol.md)；主站实时调优见 [主站优化指南](../queries/ethercat-master-optimization.md)。

## 局限与风险

- **开源与许可：** 官方绑定仓 `bnjmnp/pysoem` 已开源，Python 绑定层 `LICENSE` 为 **MIT**；底层封装的 [SOEM](./soem.md) 为 GPLv2+ link exception。
- **权限与系统驱动依赖：** Linux 运行需要管理员（root / `CAP_NET_RAW`）权限；Windows 需要安装启用 WinPcap API 兼容模式的 Npcap 或 WinPcap。
- EtherCAT 协议本身不开源，协议栈代码开源，ESC 硬件芯片需单独购买（文章避坑提醒）。

## 源码运行时序图

以下时序基于官方仓库 `bnjmnp/pysoem @ de6aff7` 中 `examples/basic_example.py` 与 `src/pysoem/pysoem.pyx` 整理（`usage: python basic_example.py <adapter>`）：

```mermaid
sequenceDiagram
    autonumber
    actor User as 运行脚本 basic_example.py
    participant Ex as BasicExample (examples/basic_example.py)
    participant M as pysoem.Master (src/pysoem/pysoem.pyx)
    participant S as 底层 SOEM C 库 (cpysoem)

    User->>Ex: python basic_example.py <adapter>
    Ex->>M: master.open(ifname)
    M->>S: ec_init / ec_init_redundant
    Ex->>M: master.config_init() 扫描从站
    Ex->>M: master.config_map() 与 config_dc() 映射 PDO / 分布式时钟
    Ex->>M: master.state_check(SAFEOP_STATE)
    Ex->>Ex: 启动 _check_thread 与 _processdata_thread
    Ex->>M: master.state = OP_STATE 与 write_state()
    loop _pdo_update_loop / _processdata_thread
        Ex->>M: send_processdata() & receive_processdata()
        M->>S: ec_send_processdata / ec_receive_processdata
    end
    Ex->>M: 退出前置 INIT_STATE 并 close()
```

## 关联页面

- [soem](./soem.md)
- [soem-qt](./soem-qt.md)
- [ethercat-protocol](../concepts/ethercat-protocol.md)
- [ethercat-opensource-libs-wechat](../overview/ethercat-opensource-libs-wechat.md)
- [Robot Software System Integration · 机器人软件系统集成](../methods/robot-software-integration.md)：pysoem 作为 SOEM 的 Python 封装，在上位机联调阶段用于将 EtherCAT 从站节点与 PDO/SDO 通信接入机器人软件系统。
- [Robot Control System Architecture · 机器人控制系统架构](../methods/robot-control-architecture.md)：在机器人控制系统架构中承担非硬实时上位机侧的现场总线扫描与参数配置角色，与底层硬实时周期控制环路分工。

## 参考来源

- [sources/repos/pysoem.md](../../sources/repos/pysoem.md)
- [sources/blogs/wechat_ethercat_opensource_libs_qt_adventure.md](../../sources/blogs/wechat_ethercat_opensource_libs_qt_adventure.md)
- [sources/raw/wechat_ethercat_opensource_libs_qt_adventure_2026-10-14.md](../../sources/raw/wechat_ethercat_opensource_libs_qt_adventure_2026-10-14.md)

## 推荐继续阅读

- EtherCAT Technology Group：<https://www.ethercat.org/>
- 文章原文：<https://mp.weixin.qq.com/s/C34QLsVb7Sd-GlvPvQlGKQ>

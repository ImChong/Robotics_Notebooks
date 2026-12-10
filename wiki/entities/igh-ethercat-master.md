---
type: entity
project_id: igh-ethercat-master
code: "https://gitlab.com/etherlab.org/ethercat"
tags: [ethercat, fieldbus, open-source, master, embedded, realtime]
status: complete
updated: 2026-12-10
original: ../../sources/blogs/wechat_ethercat_opensource_libs_qt_adventure.md
related:
  - ./soem.md
  - ../queries/ethercat-master-optimization.md
  - ../concepts/ethercat-protocol.md
  - ../overview/ethercat-opensource-libs-wechat.md
  - ../overview/cpp-motion-control-open-source-libraries-map.md
sources:
  - ../../sources/blogs/wechat_ethercat_opensource_libs_qt_adventure.md
  - ../../sources/raw/wechat_ethercat_opensource_libs_qt_adventure_2026-10-14.md
  - ../../sources/blogs/wechat_qt_adventure_cpp_motion_control_libs_2026-11-02.md
summary: "IgH EtherCAT Master (EtherLab)：以 Linux 内核模块形式实现的开源 EtherCAT 主站，文章将其定位为「高性能硬实时」首选。"
---

# IgH EtherCAT Master (EtherLab)

## 一句话定义

以 Linux 内核模块形式实现的开源 EtherCAT 主站，文章将其定位为「高性能硬实时」首选。（分类：EtherCAT 主站；语言/形态：C，Linux 内核模块）

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| EtherCAT | Ethernet for Control Automation Technology | 工业以太网现场总线 |
| DC | Distributed Clock | 从站分布式时钟同步 |
| PREEMPT_RT | Linux real-time preemption patch | Linux 实时内核路径 |

## 为什么重要

- 在 [EtherCAT 开源库清单](../overview/ethercat-opensource-libs-wechat.md) 中属于「主站」一栏，是机器人关节总线工具链的一环。
- 微秒级同步、Linux 实时工控主机；与用户态 [SOEM](./soem.md) 构成主站选型对照。

## 核心原理

文章对该项目的描述（以下均为文章声明，未独立核查）：

- 语言：C；运行形态为 Linux 内核模块（内核态）。
- 文章称其实时性最强、DC 同步精度极高，在工业 CNC 与机器人中大量生产使用。
- 文章称仅支持 Linux（Preempt-RT / Xenomai），移植难度高。
- 文章选型句：Linux 硬实时、机器人/CNC 高同步 → IgH EtherLab；高同步伺服场景优先 IgH（SOEM 的 DC 精度弱于它）。

### 架构流程图

```mermaid
flowchart TD
  APP["工业 CNC / 机器人实时应用"] --> USR["用户态库\nLGPL v2.1 接口"]
  USR --> KMOD["IgH EtherCAT Master 内核模块\nGPL v2 · Linux 内核态（PREEMPT_RT / Xenomai）"]
  KMOD --> NIC["网卡驱动与物理网口"]
  NIC --> BUS["EtherCAT 从站链\n微秒级周期同步与高精度 DC 分布式时钟"]
```

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

- 适用场景：微秒级同步、Linux 实时工控主机；与用户态 [SOEM](./soem.md) 构成主站选型对照。
- 官方地址：<https://gitlab.com/etherlab.org/ethercat>（已核查 `etherlab.org/ethercat @ 4e69dfe`）
- 协议背景见 [EtherCAT 协议基础](../concepts/ethercat-protocol.md)；主站实时调优见 [主站优化指南](../queries/ethercat-master-optimization.md)。

## 局限与风险

- **开源状态：** 已开源——已核查上游 GitLab 仓库（`4e69dfe`），内核主站模块采用 **GPL v2**（`COPYING`），用户态库采用 **LGPL v2.1**（`COPYING.LESSER`）。
- **推测/待核查：** 内核态主站通常需要专用网卡驱动并随内核版本维护，这是移植成本的主要来源（推测，来自对内核模块形态的一般理解，非文章内容）。
- EtherCAT 协议本身不开源，协议栈代码开源，ESC 硬件芯片需单独购买（文章避坑提醒）。

## 一手资料核对（2026-11-03）

> 来自 [C/C++ 运动控制开源库清单](https://mp.weixin.qq.com/s/RIXXIltQ0ABoBO_OVLZTZw) 的交叉核对；以一手资料为准。

| 项 | 内容 |
|----|------|
| **仓库** | [https://gitlab.com/etherlab.org/ethercat](https://gitlab.com/etherlab.org/ethercat) |
| **许可（核查）** | GPL v2（COPYING）；用户态库 LGPL v2.1（COPYING.LESSER） |
| **最近提交** | 2026-11-02 |
| **论文 / 文档** | 无论文；官方站点 etherlab.org |

- **文章说法：** C；许可 GPL；工业级 EtherCAT 主站，硬实时（Linux RT 补丁）
- **核对结论：** 仓库同时含 COPYING（GPLv2）与 COPYING.LESSER（LGPL v2.1），文章只写 GPL；硬实时依赖内核补丁来自文章，未在许可文件中核对。

## 关联页面

- [MIT 模式模拟 CSP：前馈优先的内环整定与五关验证](../methods/mit-mode-csp-emulation-tuning.md) — 周期位置模式接入关节阻抗时，需在主站与驱动器之间核对目标单位、PDO 和同步周期。
- [PID Control（比例-积分-微分控制）](../methods/pid-control.md) — 主站抖动和同步影响上层反馈时序，内核态运行不自动保证伺服参数或闭环稳定性。

- [soem](./soem.md)
- [ethercat-master-optimization](../queries/ethercat-master-optimization.md)
- [ethercat-protocol](../concepts/ethercat-protocol.md)
- [ethercat-opensource-libs-wechat](../overview/ethercat-opensource-libs-wechat.md)

## 参考来源

- [sources/blogs/wechat_ethercat_opensource_libs_qt_adventure.md](../../sources/blogs/wechat_ethercat_opensource_libs_qt_adventure.md)
- [sources/raw/wechat_ethercat_opensource_libs_qt_adventure_2026-10-14.md](../../sources/raw/wechat_ethercat_opensource_libs_qt_adventure_2026-10-14.md)

## 推荐继续阅读

- EtherCAT Technology Group：<https://www.ethercat.org/>
- 文章原文：<https://mp.weixin.qq.com/s/C34QLsVb7Sd-GlvPvQlGKQ>

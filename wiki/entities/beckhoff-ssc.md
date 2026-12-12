---
type: entity
project_id: beckhoff-ssc
tags: [ethercat, fieldbus, open-source, slave, embedded, realtime]
status: complete
updated: 2026-12-12
related:
  - ./soes.md
  - ../concepts/ethercat-protocol.md
  - ../overview/ethercat-opensource-libs-wechat.md
original:
  - ../../sources/sites/next500-20261212-0117-beckhoff-ssc.md
sources:
  - ../../sources/sites/next500-20261212-0117-beckhoff-ssc.md
  - ../../sources/blogs/wechat_ethercat_opensource_libs_qt_adventure.md
  - ../../sources/raw/wechat_ethercat_opensource_libs_qt_adventure_2026-10-14.md
summary: "Beckhoff SSC (EtherCAT Slave Stack Code)：倍福官方 EtherCAT 从站栈源码，ETG 会员免费获取，不在公开 GitHub 仓库发布。"
---

# Beckhoff SSC (EtherCAT Slave Stack Code)

## 一句话定义

倍福官方 EtherCAT 从站栈源码，ETG 会员免费获取，不在公开 GitHub 仓库发布。（分类：EtherCAT 从站协议栈；语言/形态：C（官方从站栈源码））

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ETG | EtherCAT Technology Group | 协议官方组织 |
| ESC | EtherCAT Slave Controller | 从站硬件芯片（如 ET1100 / LAN9252 / ET1815） |
| EtherCAT | Ethernet for Control Automation Technology | 工业以太网现场总线 |

## 为什么重要

- 在 [EtherCAT 开源库清单](../overview/ethercat-opensource-libs-wechat.md) 中属于「从站协议栈」一栏，是机器人关节总线工具链的一环。
- 可作为开发 EtherCAT 从站的参考实现；原型阶段可先用 [SOES](./soes.md)。

## 核心原理

Beckhoff 的 ET9300 产品说明将 ANSI C 从站参考栈、硬件访问层与 SSC Tool 分开：工具面向具体设备配置生成栈代码与 ESI，驱动应用仍需实现自身对象和过程数据。官方功能列表包括从站状态机、CoE、AoE、EoE、FoE、分布式时钟及同步看门狗；CiA402 明确列作示例，而非量产伺服器的完整功能保证。

```mermaid
flowchart LR
  ETG["ETG 官网会员申请<br/>(非 GitHub 公开仓库)"] --> SSC["Beckhoff SSC<br/>(C 官方从站协议栈源码)"]
  SSC --> ESC["ESC 硬件芯片<br/>(ET1100 / LAN9252 / ET1815)"]
  ESC --> TEST["量产从站与一致性测试<br/>(原型阶段可先用 SOES)"]
```

## 源码运行时序图

**不适用**：ETG 将 SSC 包限制在会员渠道；这次只核对公开的 ET9300 产品说明和官方下载条件，没有拿到或审查源码，不绘制猜测的调用时序。

## 工程实践

- 适用场景：可作为开发 EtherCAT 从站的参考实现；原型阶段可先用 [SOES](./soes.md)。
- 官方入口：[Beckhoff ET9300 产品说明](https://www.beckhoff.com/en-us/products/i-o/ethercat-development-products/etxxxx-software/et9300.html) · [ETG SSC 下载](https://www.ethercat.org/ssc/)
- 协议背景见 [EtherCAT 协议基础](../concepts/ethercat-protocol.md)；主站实时调优见 [主站优化指南](../queries/ethercat-master-optimization.md)。

## 局限与风险

- **开放范围：** Beckhoff 提供用该栈的许可入口，ETG 下载须会员资格；不能据此将源码归为公众可匿名获取的开源仓库。
- 公开页面列举协议功能和设备类型，但没有独立核实特定 ESC 的固件版本或周期性能；参考栈的可用性不替代自有从站的一致性测试和认证。

## 关联页面

- [soes](./soes.md)
- [ethercat-protocol](../concepts/ethercat-protocol.md)
- [ethercat-protocol](../concepts/ethercat-protocol.md)
- [ethercat-opensource-libs-wechat](../overview/ethercat-opensource-libs-wechat.md)
- [PID Control（比例-积分-微分控制）](../methods/pid-control.md) — 从站栈承载过程数据，实际电机反馈环仍需驱动器应用实现；受限源码不等于公开实现。
- [MIT 模式模拟 CSP：前馈优先的内环整定与五关验证](../methods/mit-mode-csp-emulation-tuning.md) — 对照 CSP 位置目标到关节阻抗目标的接口适配，先核实 PDO/控制模式，不能由 SSC 存在推断伺服能力。

## 参考来源

- [固定原文核对](../../sources/sites/next500-20261212-0117-beckhoff-ssc.md)：SSC Tool 可针对配置生成栈代码和 ESI；CiA402 在功能清单列为示例。ETG 下载要求会员资格，公开厂商资料不是开放授权，也不证明特定从站可通过测试。

- [sources/blogs/wechat_ethercat_opensource_libs_qt_adventure.md](../../sources/blogs/wechat_ethercat_opensource_libs_qt_adventure.md)
- [sources/raw/wechat_ethercat_opensource_libs_qt_adventure_2026-10-14.md](../../sources/raw/wechat_ethercat_opensource_libs_qt_adventure_2026-10-14.md)

## 推荐继续阅读

- EtherCAT Technology Group：<https://www.ethercat.org/>
- 文章原文：<https://mp.weixin.qq.com/s/C34QLsVb7Sd-GlvPvQlGKQ>

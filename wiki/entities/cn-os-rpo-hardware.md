---
type: entity
tags: [repo, china-embodied-opensource, open-source, 萝卜派对-roboparty]
status: complete
updated: 2026-09-06
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/rpo_hardware.md
summary: "萝卜派对（RoboParty） 开源项目 rpo_hardware（硬件开源）：RPO 人形硬件设计文件：机械结构、PCB、BOM 与制造资产…"
institutions:
  - roboparty
original: ../../sources/repos/rpo_hardware.md
---

# rpo_hardware

## 一句话定义

**rpo_hardware** 是 [萝卜派对（RoboParty）](https://github.com/Roboparty) 公开的 **硬件开源** 开源项目：RPO 人形硬件设计文件：机械结构、PCB、BOM 与制造资产

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第一层** 分组。
- 与 [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) 同源策展；本页为 **独立详情节点**，便于从公司清单跳到机制与入口说明。

## 核心原理

| 字段 | 内容 |
|------|------|
| 机构 | 萝卜派对（RoboParty） |
| 类别 | 硬件开源 |
| 官方组织 | https://github.com/Roboparty |

### 架构流程图

```mermaid
flowchart TD
  ROOT["rpo_hardware (RPO / Roboto Origin 开源硬件库)"] --> V1["V1.0 兼容分支 (atom01_mechanic + atom01_pcb 分立电源/CAN 板)"]
  ROOT --> V2["V2.0 推荐分支 (roboto_origin_mechanic + roboto_origin_pcb)"]
  V2 --> MECH["机械系统 (加固结构 / 腰部限位开关 / 限位销标定 / 背板主控开关 / STL)"]
  V2 --> PCB["单板集成 PCB (电源管理与通信接口单板化 / Gerber 与原理图)"]
  V1 --> OUT["CAD、PCB、BOM、URDF 与制造资产 (CERN-OHL-W-2.0)"]
  MECH --> OUT
  PCB --> OUT
```

## 源码运行时序图

**不适用**：官方仓 `Roboparty/rpo_hardware` 仅公开机械结构 CAD、PCB 与 URDF 硬件设计文件，不含闭环训练或控制软件运行时。

## 工程实践

1. 从官方 GitHub/Gitee 组织检索 `rpo_hardware` 仓库并核对 README 许可与依赖。
2. 对照本库 [424 项覆盖索引](../queries/china-domestic-opensource-424-coverage.md) 查看同公司其它入口是否共用训练/部署链路。
3. 若与既有方法页（如 RL 框架、VLA、SDK）主题相同，优先读关联页中的「开源入口」小节，避免重复维护平行叙事。

## 局限与风险

- 公众号清单为 **策展快照**（2026-09-06）；仓库更名、归档或许可证变化须回官方组织页核实。
- **开源状态**：以仓库 README 与 release 为准（入库日按文章描述归纳，未逐仓 clone 验证）。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人模型描述与资产接入](../methods/robot-model-description-workflow.md)：对照相关方法与适用场景。
- [参数化 CAD 建模流程](../methods/parametric-cad-workflow.md)：对照相关方法与适用场景。

## 参考来源

- [rpo_hardware 源码归档](../../sources/repos/rpo_hardware.md)（<https://github.com/Roboparty/rpo_hardware>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [萝卜派对（RoboParty） 官方组织](https://github.com/Roboparty)

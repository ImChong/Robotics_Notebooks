---
type: entity
project_id: neoworld-studio-web
project: https://doxibot.com/
tags: [simulation, 3d, tool, doxi-ai]
status: complete
updated: 2026-11-30
summary: "NeoWorld Studio 的在线登录入口；区分产品入口、研究论文、数据集和自部署代码。"
original: ../../sources/sites/neoworld-studio-web.md
sources:
  - ../../sources/sites/neoworld-studio-web.md
  - ../../sources/sites/neoworld-3.md
related:
  - ../methods/robot-simulation-scene-generation.md
  - ./paper-neoworld-3.md
  - ../tasks/manipulation.md
  - ./dataset-neoworld-10k.md
---

# NeoWorld Studio：交互式场景构建网页入口 | NeoWorld Studio Web Entry

## 一句话定义

NeoWorld Studio 是 [NeoWorld-3](./paper-neoworld-3.md) 方法对应的应用；此节点记录公开登录入口和可核实的使用边界，不替代论文详情。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| USD | Universal Scene Description | 场景及物理数据的交换表示 |
| URDF | Unified Robot Description Format | 刚体、碰撞和关节描述 |
| CEM | Cross-Entropy Method | 从较好候选更新采样分布 |
| RGB-D | Red, Green, Blue and Depth | 颜色与深度的观测 |

## 为什么重要

评估[仿真场景生成](../methods/robot-simulation-scene-generation.md)工具时，能看到演示、能登录使用和能自行部署是三件事。对[操作任务](../tasks/manipulation.md)，还需要验收实际产物是否能进目标模拟器。

## 核心原理

官方说明将应用协调层、NeoMCP 代理工具接口与 NeoSDK 几何工具分开。公开网页只核对到登录入口；技术细节以论文与文档为准，并不能推知当前线上功能集。

```mermaid
flowchart LR
  U["公开登录入口"] --> S["登录后能力未核验"]
  D["官方文档和研究演示"] --> R["了解方法与资产，不替代登录实测"]
```

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

只要目的是直接取资产，可绕开账户流程而使用公开 [NeoWorld-10K](./dataset-neoworld-10k.md)。如果实际试用网页，先确认是否准许上传素材、可导出哪些格式、是否保留碰撞体和关节数据，再用小型非敏感样件验收。

## 局限

没有登录或上传内容，不能确认账号开放、付费、配额、数据留存或实际导出支持。Studio 与 NeoSDK 的公开仓仅有文档，不能当作自部署源码；[NeoWorld-Pro](./paper-neoworld-pro.md) 的代码是另一项目。

## 关联页面

- [仿真场景生成](../methods/robot-simulation-scene-generation.md)
- [NeoWorld-3](./paper-neoworld-3.md)
- [机器人操作](../tasks/manipulation.md)
- [NeoWorld-10K](./dataset-neoworld-10k.md)

## 参考来源

- [一手资料：neoworld-studio-web](../../sources/sites/neoworld-studio-web.md)
- [一手资料：neoworld-3](../../sources/sites/neoworld-3.md)

## 推荐继续阅读

先看 [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)，再按任务检查比例、关节、接触和仿真器的可移植性。

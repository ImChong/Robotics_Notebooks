---
type: entity
tags: [repo, tooling, dashboard, geospatial, data-integration]
status: complete
updated: 2026-12-12
project_id: world-monitor
project: https://www.worldmonitor.app/
code: https://github.com/koala73/worldmonitor
repository_owner: koala73
summary: "World Monitor 是把多种公开数据整理到地图和面板中的开源项目；以地震图层为例，可观察采集、缓存、回退与前端渲染的分层。"
sources:
  - ../../sources/repos/world-monitor.md
original:
  - ../../sources/repos/world-monitor.md
related:
  - ../methods/robot-sensor-integration.md
  - ../methods/robot-software-integration.md
---

# World Monitor: Public-Data Dashboard · 公开数据地图与仪表盘

## 一句话定义

World Monitor 将多个来源的信息整理成地图图层与指标面板。这里以公开地震通报为例：它汇总既有观测记录，而不是用地图自行检测或预测地震。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| USGS | United States Geological Survey | 其中一个公开地震数据来源 |
| NRCan | Natural Resources Canada | 其中一个公开地震数据来源 |
| RPC | Remote Procedure Call | 前端请求后端地震数据的调用方式 |
| TTL | Time to Live | 缓存有效期，不代表源观测数据年龄 |
| MCP | Model Context Protocol | 项目提供的一种程序化访问接口 |

## 为什么重要

地图上的空白既可能表示没有事件，也可能意味着源数据过期、请求失败或图层还没准备好。对公共信息看板和机器人运维面板，这些状态必须分开，否则容易把没收到数据误判成没有发生异常。

## 核心原理

- **采集与展示分离。** 地震采集脚本合并 USGS 和 NRCan 的公开记录并发布快照；处理前端查询的后端从快照读取，不是每打开网页就重新请求这些上游。
- **启动数据与请求回退。** 页面可以先消费预加载结果；没有可用预加载时通过带缓存和超时的前端请求访问后端。超时或异常不应被解读为地震不存在。
- **界面多，数据不一定同权。** 官方提供网页以及其他客户端；服务条款、各客户端可用功能和上游数据条件应分别核对。

```mermaid
flowchart LR
  A["公开地震观测记录"] --> B["采集任务合并数据"]
  B --> C["缓存快照"]
  C --> D["后端数据服务"]
  D --> E["地震地图图层"]
  E --> F["核对来源与记录时间"]
```

## 源码运行时序图

按固定提交核对[地图数据加载](https://github.com/koala73/worldmonitor/blob/1d5de2e6fd86bef21cf30e2b68596e7b6006afa5/src/app/data-loader.ts)、[地震客户端](https://github.com/koala73/worldmonitor/blob/1d5de2e6fd86bef21cf30e2b68596e7b6006afa5/src/services/earthquakes.ts)、[后端 RPC](https://github.com/koala73/worldmonitor/blob/1d5de2e6fd86bef21cf30e2b68596e7b6006afa5/server/worldmonitor/seismology/v1/list-earthquakes.ts) 与[采集脚本](https://github.com/koala73/worldmonitor/blob/1d5de2e6fd86bef21cf30e2b68596e7b6006afa5/scripts/seed-earthquakes.mjs)。图示仅涵盖公开地震记录。

```mermaid
sequenceDiagram
  participant J as 地震采集任务
  participant C as 数据快照
  participant D as 地图数据加载器
  participant F as 地震客户端
  participant R as 地震 RPC
  J->>C: 定期归并公开记录并发布快照
  D->>F: fetchEarthquakes
  alt 有非空预加载数据
    F-->>D: 返回预加载记录
  else 无可用预加载数据
    F->>F: 经过缓存与失败回退逻辑
    opt 需要请求服务
      F->>R: listEarthquakes
      R->>C: readRequiredSeed
      C-->>R: 快照记录
      R-->>F: 返回列表
    end
    F-->>D: 返回可用数据或回退结果
  end
  D->>D: setEarthquakes 更新地图
```

## 工程实践

- 在看板上区分事件时间、最后采集成功时间与最后界面刷新时间。
- 数据断流示例可用合成事件测试：分别验证源正常但为空、源超时而命中旧缓存、以及没有缓存的状态。
- 迁移到机器人运维面板时，只借鉴来源标注和数据新鲜度，不把第三方看板用作实时控制输入。

## 局限与风险

- 聚合结果受各源时间差、覆盖范围和缓存影响，不能替代官方预警、现场观测或安全决策。
- 平台源码为 AGPL-3.0-only；官方列出的部分薄客户端采用 MIT，托管服务和上游数据另有条款。这里未进行部署或发起现场数据请求。

## 关联页面

- [机器人传感器接口与集成](../methods/robot-sensor-integration.md)：区分源采集时刻与下游显示时刻。
- [机器人软件系统集成](../methods/robot-software-integration.md)：核对数据可用性与失效降级。

## 参考来源

- [World Monitor 官方资料与源码核对记录](../../sources/repos/world-monitor.md)

## 推荐继续阅读

- [项目官方文档](https://www.worldmonitor.app/docs)
- [固定提交许可证说明](https://github.com/koala73/worldmonitor/blob/1d5de2e6fd86bef21cf30e2b68596e7b6006afa5/docs/license.mdx)

---
type: entity
project_id: beszel
project: https://beszel.dev/
code: https://github.com/henrygd/beszel
tags: [tooling, observability, monitoring, linux, docker, henrygd]
status: complete
updated: 2026-11-30
summary: "Beszel 是 MIT 许可的自托管主机监控工具，结合 Hub 与 Agent 留存资源及容器指标并发出告警，可用于机器人研发后台和仿真工作站巡检。"
related:
  - ../concepts/observability-logs-metrics-tracing.md
  - ../methods/robot-software-integration.md
  - ../methods/robot-control-architecture.md
  - ./perfetto.md
  - ../../roadmap/depth-sim2real.md
original:
  - ../../sources/repos/henrygd-beszel.md
sources:
  - ../../sources/repos/henrygd-beszel.md
---

# Beszel: Lightweight Self-Hosted Server Monitoring · 轻量自托管主机监控

## 一句话定义

Beszel 让各主机上的 Agent 采集指标，由基于 PocketBase 的 Hub 集中存储、展示历史曲线并检查告警条件。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CPU | Central Processing Unit | 主机与容器的处理器使用率 |
| GPU | Graphics Processing Unit | 视系统支持采集使用率、功耗等 |
| SSH | Secure Shell | Hub 可主动连接的指标传输方式 |
| CBOR | Concise Binary Object Representation | 新版 Agent 指标请求与响应使用的二进制编码 |
| S.M.A.R.T. | Self-Monitoring, Analysis and Reporting Technology | 支持设备的磁盘健康数据 |

## 为什么重要

机器人训练机、仿真工作站和推理服务离线时，资源曲线能先回答「磁盘是否快满、GPU 是否繁忙、容器何时掉线」，帮助 [机器人软件集成](../methods/robot-software-integration.md) 分清宿主资源问题与应用故障。若要回答某次控制超期究竟发生在哪个线程，仍要按 [控制软件架构](../methods/robot-control-architecture.md) 的观测边界检查应用埋点与系统 trace。

## 核心原理

- **Agent**：按 Hub 的请求返回系统快照，先查采集缓存；需要更新时读取系统指标并按配置补充容器等数据。GPU、磁盘传感器、服务状态取决于平台、访问权限及运行形态。
- **传输**：HTTPS 上的 WebSocket 连接由 Agent 发起，连接后 Hub 请求指标；受信网络可用 Hub 发起的 SSH 路径。当前代码优先用有效的 WebSocket；并非每次 WebSocket 请求超时都会转 SSH。
- **Hub**：写入系统与可用的容器 `1m` 记录，按更长窗口聚合做历史视图，并基于状态和指标配置处理告警。管理界面和数据存储集中在 Hub。

```mermaid
flowchart LR
  Host["主机与可选容器运行时"] --> Agent["Agent：采集与快照缓存"]
  Agent <-->|"指标请求和应答"| Hub["Hub：刷新与写入"]
  Hub --> Records["PocketBase：样本与长期聚合"]
  Records --> UI["历史曲线和主机状态"]
  Hub --> Alert["按策略检查告警"]
```

## 源码运行时序图

以下以正常的 WebSocket 历史采集为例，函数名对应[固定提交归档](../../sources/repos/henrygd-beszel.md)。实时订阅与首次连接后的专用磁盘查询并不包含在这条路径内。

```mermaid
sequenceDiagram
  participant A as Agent
  participant H as Hub
  participant P as PocketBase
  participant R as RecordManager
  A->>H: 发起 WebSocket，完成 Hub/Agent 认证
  loop 每次历史刷新
    H->>H: StartUpdater 调度 update
    H->>A: fetchDataFromAgent 发送 GetData 请求
    A->>A: GetDataHandler 调用 gatherStats，读取缓存或采集
    A-->>H: 返回主机快照与可用的容器指标
    H->>P: createRecords 事务写入 1m 样本与系统状态
  end
  R->>P: CreateLongerRecords 聚合近端样本
```

## 工程实践

1. 先在独立工作站上比较 Agent 采样值与宿主工具，核对时间戳、空闲和无数据是否可区分，之后再决定是否采容器和硬件传感器。不要让采集占用高优先级运控线程。
2. 跨网络默认用受限入口和 HTTPS WebSocket，管理页面最小授权；注册 token 不进仓库。容器运行时 socket 是敏感宿主接口，即便挂载标成只读也不要把它视为 API 权限隔离。不需要容器指标时可避免授予该访问。
3. 用非生产主机验收上线、离线、恢复三种状态，核对告警时延与数据保留；单独备份 Hub 并做恢复演练。对关键告警另设独立存活检查，避免 Hub 自身故障时无人收到通知。

## 局限与风险

历史样本和长窗曲线不能看见毫秒级抖动，也不能验证轨迹、控制器安全或任务成功率。Docker / Podman 下的可见指标不是原生安装的无条件子集或全集，需按宿主逐项验证；本次仅核对源代码与官方文档，没有实测采集开销、部署或告警投递。

## 关联页面

- [可观测性：日志、指标、追踪](../concepts/observability-logs-metrics-tracing.md)
- [Perfetto：定位调度和应用事件](./perfetto.md)
- [Sim2Real 部署工程闭环](../../roadmap/depth-sim2real.md)

## 参考来源

- [Beszel 官方仓库、文档与源码归档](../../sources/repos/henrygd-beszel.md)

## 推荐继续阅读

- [Beszel 快速开始](https://beszel.dev/guide/getting-started)
- [连接模型与安全边界](https://beszel.dev/guide/security)
- [控制环路延迟建模](../formalizations/control-loop-latency-modeling.md)

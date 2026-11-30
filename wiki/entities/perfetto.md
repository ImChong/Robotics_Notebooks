---
type: entity
tags: [tooling, tracing, profiling, observability, linux, google]
status: complete
updated: 2026-11-29
project_id: perfetto
project: https://perfetto.dev/
code: https://github.com/google/perfetto
summary: "Perfetto：Google 开源的系统追踪、性能剖析与分析工具。用统一时间线定位应用切片、线程调度与 CPU 竞争，用 PerfettoSQL 复查长尾延迟和缺失数据。"
sources:
  - ../../sources/repos/perfetto.md
original:
  - ../../sources/repos/perfetto.md
related:
  - ../methods/robot-software-integration.md
  - ../methods/robot-control-architecture.md
  - ../formalizations/control-loop-latency-modeling.md
  - ../concepts/observability-logs-metrics-tracing.md
  - ../queries/real-time-control-middleware-guide.md
---

# Perfetto: System Tracing, Profiling and Analysis · 系统追踪、性能剖析与分析

## 一句话定义

Perfetto 是一套录制、可视化和查询系统事件的工具，用同一时间线区分「线程没拿到 CPU」「代码实际算得慢」和「线程在等别的资源」。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SDK | Software Development Kit | 应用内埋点开发包 |
| IPC | Inter-Process Communication | 跨进程传递会话控制与数据提交消息 |
| SQL | Structured Query Language | 用于对事件与统计表做聚合和关联 |
| CPU | Central Processing Unit | 调度事件揭示线程何时获得计算时间 |

## 为什么重要

平均推理耗时正常时，偶发控制超期仍可能由线程唤醒后排队、回调阻塞或跨进程等待造成。将业务事件与内核调度放在同一时间线，通常比只看单段计时更容易定位瓶颈。

## 核心原理

| 部件 | 做什么 |
|---|---|
| Consumer | 用 TraceConfig 选数据源、目标缓冲区、容量与会话时长，并控制录制 |
| Producer | 应用 SDK 产生 Track Event；Linux 的 `traced_probes` 可读取内核 ftrace 等数据源 |
| Tracing Service | 管理会话和中心缓冲区；多进程录制时从 producer 共享内存接收数据，按配置汇入会话缓冲区 |
| Perfetto UI / Trace Processor | 分别提供交互式时间线和 PerfettoSQL 查询；查询 `slice`、`sched`、`thread_state`、`stats` 等表要看具体录制内容 |

`RING_BUFFER` 覆盖旧数据，适合保留故障前的最近窗口；`DISCARD` 在满后丢弃新数据。采得越多不一定越好：内核、共享内存和中心缓冲区都可能各自丢数据。

### 系统级录制流程

```mermaid
flowchart LR
  CLI["Consumer: TraceConfig"] --> S["Tracing Service: 管理会话"]
  S -->|"启用选定数据源"| P["Producers: SDK / traced_probes"]
  APP["应用事件: 回调与推理切片"] --> P
  K["Linux ftrace: 内核缓冲"] --> P
  P -->|"编码事件并提交"| B["Producer 共享内存"]
  B --> C["会话中心缓冲区"]
  C --> F["Trace 文件"]
  F --> UI["Perfetto UI"]
  F --> SQL["Trace Processor / PerfettoSQL"]
```

## 源码运行时序图

下图对应 [v59.1 的 `examples/sdk/example.cc`](https://github.com/google/perfetto/blob/v59.1/examples/sdk/example.cc)。这个示例使用进程内后端；它与上图的多进程录制是两种模式，不会从 Linux 内核收集调度事件。

```mermaid
sequenceDiagram
  participant App as example.cc main
  participant SDK as Tracing SDK / TrackEvent
  participant Session as TracingSession / in-process backend
  participant File as example.pftrace
  App->>SDK: Initialize kInProcessBackend and register TrackEvent
  App->>SDK: NewTrace
  SDK-->>App: TracingSession
  App->>Session: Setup 1024 KiB buffer and rendering category
  App->>Session: StartBlocking
  App->>SDK: DrawGame slice, two DrawPlayer slices, Framerate counter
  SDK->>Session: 提交已编码的 Track Event
  App->>SDK: TrackEvent::Flush
  App->>Session: StopBlocking and ReadTraceBlocking
  Session-->>App: trace bytes
  App->>File: 写出二进制 trace
```

## 工程实践

1. **从 Linux 台架开始**：先按 [Linux cookbook](https://perfetto.dev/docs/getting-started/linux-cookbook) 小窗口采集 `sched_switch` 和 `sched_waking`。如果要在同一会话看到应用事件，让应用使用系统后端并启用 `track_event`；不要把进程内示例误当成系统级采集。
2. **标出责任边界**：先在非硬实时线程记录传感帧到达、执行器命令入队、推理开始和返回；尽可能用同一个帧或命令序号关联。GPU 提交函数返回可能只代表排队，不能代替设备执行完成；主机写命令也不代表驱动器已经执行。
3. **先验数据，再查长尾**：在 `thread_state` 区分可运行但未获 CPU 和阻塞，通过 `sched` 查运行区间，再与业务 `slice` 对齐。用 `stats` 检查 `data_loss` 和相关缓冲区计数，与关闭追踪时的周期分布和超期计数做对照。
4. **工具分工**：Perfetto 更适合查本机进程、线程和调度细节；云边跨服务请求可用 OpenTelemetry；话题、传感量和机器人业务状态可保存在 [MCAP](./mcap-log-format.md)。三者可并用，但要注明时钟域。

### 最小验证：录制后用 SQL 抽查

在 Linux 上用 v59.1 发布包编译官方进程内示例，得到 `example.pftrace`；再用同版本 Trace Processor 查询。闭合的切片有开始时间 `ts` 和时长 `dur`（计量单位为纳秒）；这个例子只验证录制与解析，不测真机控制时延。

```sql
SELECT name, COUNT(*) AS n
FROM slice
WHERE name IN ('DrawGame', 'DrawPlayer')
GROUP BY name
ORDER BY name;
```

实测 `DrawGame` 有 1 条、`DrawPlayer` 有 2 条，另在计数器轨道查到 `Framerate = 120`（示例显式写入的值，不是测得的帧率）。

## 局限与风险

- 内核事件取决于系统权限、可用 tracepoint 和内核配置。按目标环境核对；跨主机、GPU 与微控制器需要处理时间对齐。
- 不把阻塞式会话调用、同步文件写入或未量化开销的高频埋点放进 1 kHz 控制线程。时间线用于诊断，不是最坏延迟证明。
- 开源仓库提供 SDK、录制工具、分析引擎与界面源码（Apache-2.0）。应用内示例不等于验证了真机调度数据、ROS 2 埋点整合或设备端延迟。

## 关联页面

- [机器人软件系统集成](../methods/robot-software-integration.md)：把接口时间契约变成可测的跨进程时间线。
- [机器人控制架构](../methods/robot-control-architecture.md)：沿感知、策略与控制边界定位延迟。
- [控制环路延迟建模](../formalizations/control-loop-latency-modeling.md)：把测得的分段延迟与长尾对回控制预算。
- [可观测性](../concepts/observability-logs-metrics-tracing.md)：区分系统抓取与业务日志、指标和跨服务追踪。
- [运动控制路线：部署](../../roadmap/motion-control.md#physical-ai-l12-deployment)。

## 参考来源

- [Perfetto 官方仓库和技术文档核对归档](../../sources/repos/perfetto.md)

## 推荐继续阅读

- [Beszel：主机资源趋势与告警](./beszel.md) — 先用主机历史指标缩小故障时间窗，再用 Perfetto 判断具体线程在算、在等还是未获调度。

- [Linux 调度阻塞诊断案例](https://perfetto.dev/docs/case-studies/scheduling-blockages)
- [PerfettoSQL 入门](https://perfetto.dev/docs/analysis/perfetto-sql-getting-started)

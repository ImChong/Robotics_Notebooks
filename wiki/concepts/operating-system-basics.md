---
type: concept
tags: [systems-engineering, os, linux, scheduling, memory, deployment]
status: complete
updated: 2026-12-12
related:
  - ./ipc-inter-process-communication.md
  - ./rtos-realtime-scheduling.md
  - ./network-protocol-stack.md
  - ../queries/real-time-control-middleware-guide.md
  - ../overview/hub-systems-engineering.md
  - ../formalizations/control-loop-latency-modeling.md
original: ../../sources/sites/linux-man-pages-os-basics-control-path.md
sources:
  - ../../sources/sites/linux-man-pages-os-basics-control-path.md
  - ../../sources/sites/systems_engineering_os_network_primary_refs.md
  - ../../sources/sites/ipc_primary_refs.md
summary: "操作系统基础（进程、线程、内存、文件系统、调度）：机器人主控 Linux 上隔离运控与日志 I/O、理解抖动来源的最小知识集。"
---

# 操作系统基础（进程 / 线程 / 内存 / 文件系统 / 调度）

## 一句话定义

**操作系统基础** 解释主控板上「谁在跑、何时被抢占、内存如何映射、磁盘 I/O 如何饿死控制线程」——是诊断真机抖动时最先翻的一层。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| OS | Operating System | 管理 CPU、内存、设备与进程的系统软件 |
| IPC | Inter-Process Communication | 进程间通信（共享内存、套接字等） |
| TLB | Translation Lookaside Buffer | 地址翻译缓存，未命中会拉长延迟 |
| CFS | Completely Fair Scheduler | Linux 早期的公平调度实现 |
| EEVDF | Earliest Eligible Virtual Deadline First | Linux 自 6.6 起开始迁移的公平调度算法 |
| FS | File System | 文件系统，持久化与同步写会影响延迟 |

## 为什么重要

- 仿真里「完美策略」上真机抽搐，常见根因是 **调度抖动 / 缺页 / 同步写盘**，见 [控制环路延迟建模](../formalizations/control-loop-latency-modeling.md) 中的 $T_{\text{sched}}$。
- 进程边界决定崩溃隔离；线程边界决定能否把 1 kHz 控制与视觉推理绑在不同优先级。

## 核心原理

| 概念 | 机制 | 机器人侧含义 |
|------|------|--------------|
| **进程** | 各有虚拟地址空间；共享映射和继承的打开文件描述可能关联 | 感知、控制、日志可分进程，隔离部分故障，不保证隔离资源争用 |
| **线程** | 同进程共享全局内存和文件描述符，各有栈；Linux 按线程设置调度 | 多线程可并行或交错，但共享数据仍要同步 |
| **虚拟内存** | 页表映射；内存锁定成功后覆盖页可保持驻留 | 预分配与预触页，检查内存锁限制；驻留不等于没有 TLB 未命中 |
| **文件系统** | 缓存写入和持久化同步是不同阶段 | `fsync` 等待存储报告完成；文件同步不自动保证目录条目持久化 |
| **调度** | 策略决定可运行线程的 CPU 选择；与内核版本有关 | `SCHED_FIFO` 只是可选的实时策略，仍须核对权限、饥饿与时延 |

```mermaid
flowchart TD
    OS["主控 Linux 操作系统"] --> Proc["进程边界 (感知 / 控制 / 日志隔离)"]
    OS --> Sched["CPU 调度 (线程优先级与内核策略)"]
    OS --> Mem["虚拟内存 (预分配与锁定工作集)"]
    OS --> FS["文件系统 (异步缓冲隔离 fsync 写盘延迟)"]
    Proc --> Ctrl["1 kHz 实时控制线程"]
    Sched --> Ctrl
    Mem --> Ctrl
    FS -->|"独立核与异步队列"| Log["日志与 rosbag 持久化"]
```

## 工程实践

1. **控制线程**：在目标内核上测控制环最坏或高分位时延，再决定是否隔离 CPU 或采用实时策略；细节见 [实时运控中间件配置指南](../queries/real-time-control-middleware-guide.md)。
2. **日志与 bag**：异步队列 + 独立核/进程，禁止在力矩环内 `fprintf`/`fsync`。
3. **内存**：启动时预分配和预触页；检查锁定 API 的返回值与限额。`mlock2(MLOCK_ONFAULT)` 不会填充尚不驻留的页。
4. **观察指标**：上下文切换次数、软中断、major page fault、磁盘 await。

## 局限与风险

- 把「多线程」或「高优先级」等同于「实时」：线程仍会等共享锁或设备，持续可运行的 FIFO 线程还可能让其他任务长期得不到 CPU。
- 在 NFS/FUSE 上直接写高频日志会引入不可控网络延迟。
- 容器默认共享宿主机调度；GPU 训练 Pod ≠ 硬实时环境。

## 关联页面

- [进程间通信（IPC）](./ipc-inter-process-communication.md)
- [RTOS 与实时调度](./rtos-realtime-scheduling.md)
- [网络协议栈基础](./network-protocol-stack.md)
- [系统工程知识链](../overview/hub-systems-engineering.md)

## 参考来源

- [Linux 手册与调度文档：控制路径核对](../../sources/sites/linux-man-pages-os-basics-control-path.md)

- [OS 与网络一手资料](../../sources/sites/systems_engineering_os_network_primary_refs.md)
- [IPC 一手资料索引](../../sources/sites/ipc_primary_refs.md)

## 推荐继续阅读

- OSTEP 免费教材：<https://ostep.org/>

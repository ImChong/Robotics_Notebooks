---
type: entity
title: "NVIDIA Nsight Systems: System-Wide Performance Profiling · 系统级性能剖析"
date: 2026-12-08
updated: 2026-12-08
tags: [tooling, profiling, tracing, cuda, gpu, nvidia, deployment]
status: draft
project_id: nvidia-nsight-systems
project: https://docs.nvidia.com/nsight-systems/UserGuide/index.html
summary: "NVIDIA Nsight Systems 将 CPU、CUDA API、GPU kernel、内存拷贝及 NVTX 业务区间放在时间线上，帮助机器人团队定位推理到执行链路上的空档、同步等待与尾延迟。"
original:
  - ../../sources/sites/nvidia-nsight-systems-user-guide.md
sources:
  - ../../sources/sites/nvidia-nsight-systems-user-guide.md
related:
  - ./nvidia-cuda.md
  - ./nvidia-jetson.md
  - ./tensorrt.md
  - ./perfetto.md
  - ../methods/robot-software-integration.md
  - ../methods/robot-control-architecture.md
---

# NVIDIA Nsight Systems: System-Wide Performance Profiling · 系统级性能剖析

## 一句话定义

Nsight Systems 是 NVIDIA 的系统级追踪与采样工具：把 CPU 线程、CUDA 调用、GPU kernel 与数据搬运放到同一张时间线上，先回答「这一段延迟究竟花在哪里」。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
|---|---|---|
| NVTX | NVIDIA Tools Extension | 为应用阶段与线程资源命名 |
| CUDA | Compute Unified Device Architecture | 这里主要观察主机调用与设备端工作 |
| SM | Streaming Multiprocessor | GPU 内执行线程组的处理单元 |
| H2D / D2H | Host to Device / Device to Host | 主机内存与设备显存之间的拷贝方向 |

## 为什么重要

同一个机器人策略，GPU 前向很快，也可能因为输入迟到、CPU 提交不及时、拷贝或同步等待而错过控制周期。[机器人软件集成](../methods/robot-software-integration.md)时，用它查清应用进程与 GPU 之间的边界；再按[机器人控制架构](../methods/robot-control-architecture.md)把实际动作下发与高频伺服环分别测量，不把动作块推理耗时当成端到端延迟。

## 核心原理

| 看哪一行 | 能回答什么 | 常见误判 |
|---|---|---|
| CPU 线程、调度与 CUDA API | 主机何时提交工作、何处等待 | API 返回不代表 GPU 已执行完 |
| GPU context、stream、kernel 与拷贝 | 哪些操作真的执行、重叠或串行 | 多 stream 不保证重叠；沿关联事件查等待 |
| NVTX 区间 | 给采集、前处理、提交、后处理等业务阶段命名，并关联其中发起的 GPU 工作 | NVTX CPU 区间结束并非设备完成时间 |
| GPU Metrics | 按时间观察设备端活动或带宽 | 是设备级采样，不等同于某一进程或某个 kernel 的归因 |

先用 Systems 判断是 CPU、拷贝、同步或哪一个 GPU kernel 值得优化；确认目标 kernel 后，再用 [Nsight Compute](https://docs.nvidia.com/nsight-compute/ComputeTriage/) 做更细的硬件指标分析。

## 流程总览

```mermaid
flowchart LR
  app["目标程序：输入、推理、动作下发"] --> mark["可选 NVTX 标记与稳定采集窗口"]
  mark --> collect["nsys profile：选择 CUDA、NVTX 与调度采集"]
  collect --> report["收集完成后生成 .nsys-rep"]
  report --> timeline["GUI：关联 CPU 与 GPU 事件"]
  report --> stats["nsys stats：按报告类型汇总"]
  timeline --> fix["定位瓶颈，修改后关闭采集复测"]
  stats --> fix
```

源码运行时序图不适用：本页核对的是公开的 CLI 和报告接口，未核实可读的官方采集器/GUI 实现。

## 工程实践

下面是一轮 Linux 轻量采集示例；用自己的程序替换 `./policy_runner`。它从启动采集，最多 20 秒；若要排除启动与编译阶段，可在程序中标记暖机后的窗口，并按手册启用 `--capture-range=nvtx`。采集开关与目标平台先以本机的 `nsys profile --help` 为准。

```bash
nsys profile --trace=cuda,nvtx --duration=20 --sample=none --cpuctxsw=none -o policy_trace ./policy_runner
nsys stats --report cuda_gpu_kern_sum --report cuda_api_sum policy_trace.nsys-rep
```

- 先记录无 profiler 的基线：固定输入、batch、目标板功耗模式和预热，报告 p50、p95、p99 和超期次数。对齐相机、发送端和执行端时钟后，再声明端到端延迟。
- 上面的轻量命令刻意关闭 CPU sampling 与上下文切换采集。如果 GPU 空档怀疑来自调度或阻塞，另取短窗口收集对应数据，不从缺失轨道反推线程没有阻塞。
- CUDA Graph 优先看图级；需要逐节点定位时再用 `--cuda-graph-trace=node`。详细追踪会扰动结果，修复前后都用无 profiler 基线复测。
- 报告增大或缺事件时，先查 Diagnostics Summary、采集开关和结束时是否正常落盘；GPU Metrics 可用性取决于设备、目标平台与权限。这里核对了文档与命令语法来源，未执行 GPU 采集。

## 局限与风险

时间线的事件关联可以缩小问题位置，不能代替同步时钟、实测控制周期和硬件验收。在 Jetson 上须按实际 JetPack 配套工具版本和目标文档检查功能，不能照搬工作站的 GPU 或 CPU 采集选项。报告共享前检查其中是否包含命令参数、文件路径或应用标记等敏感信息。

## 关联页面

- [CUDA](./nvidia-cuda.md)、[TensorRT](./tensorrt.md) 与 [Jetson](./nvidia-jetson.md)：对照并区分 GPU 编程、推理执行和机载环境。
- [Perfetto](./perfetto.md)：当问题主要在线程调度或跨进程等待时，用系统级事件补证。
- [Sim2Real 纵深路线](../../roadmap/depth-sim2real.md)与 [VLA 纵深路线](../../roadmap/depth-vla.md)：把时间线排障放进真实部署验收。

## 参考来源

- [NVIDIA Nsight Systems User Guide（官方原文归档）](../../sources/sites/nvidia-nsight-systems-user-guide.md)

## 推荐继续阅读

- [NVIDIA Nsight Systems 安装指南](https://docs.nvidia.com/nsight-systems/InstallationGuide/)
- [NVIDIA Nsight Systems 采集后分析指南](https://docs.nvidia.com/nsight-systems/AnalysisGuide/)

---
type: entity
title: "NVIDIA Nsight Compute: CUDA Kernel Profiling · CUDA 内核性能剖析"
date: 2026-12-08
updated: 2026-12-08
tags: [tooling, profiling, cuda, gpu, nvidia, inference, deployment]
status: complete
project_id: nvidia-nsight-compute
project: https://docs.nvidia.com/nsight-compute/index.html
summary: "Nsight Compute 用硬件计数器和分析报告定位 CUDA kernel 的算力、访存与调度瓶颈；采集可能触发重放和改变缓存状态，不应把报告耗时当成机器人的闭环时延。"
original: ../../sources/sites/nvidia-nsight-compute-docs.md
sources:
  - ../../sources/sites/nvidia-nsight-compute-docs.md
related:
  - ./nvidia-cuda.md
  - ./tensorrt.md
  - ./nvidia-jetson.md
  - ../methods/ai-model-serving-inference.md
  - ../methods/robot-software-integration.md
---

# NVIDIA Nsight Compute: CUDA Kernel Profiling · CUDA 内核性能剖析

## 一句话定义

Nsight Compute 是 CUDA kernel 性能剖析工具，通过计数器、采样和执行配置回答「这次 GPU 内核调用主要慢在哪里」，不是端到端系统时间线。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
|---|---|---|
| SM | Streaming Multiprocessor | GPU 线程块运行所在的处理单元 |
| SOL | Speed of Light | 对照硬件吞吐峰值的指标与分析视图 |
| DRAM | Dynamic Random-Access Memory | 在这里指 GPU 设备显存访问层级 |
| NVTX | NVIDIA Tools Extension | 给应用区间命名，帮助过滤采集范围 |

## 为什么重要

在[模型推理与服务部署](../methods/ai-model-serving-inference.md)中，先确认端到端的主要开销来自 GPU 工作，再选高耗时的 kernel 细看。如果瓶颈是相机、主机队列、通信或控制线程，用系统时间线和[机器人软件集成](../methods/robot-software-integration.md)的阶段时间戳更直接。[Nsight Systems 官方指南](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)用于前一轮定位；Compute 不是它的替代品。

## 核心原理

- 先核对采集条件和 launch 规模，再用 SOL 看 SM 计算与内存吞吐。计算占优时细查执行管线；内存占优时区分 L1/TEX、L2 与 DRAM；两项都低时，排查工作量不足、指令发射和依赖延迟，不能凭占用率单独下结论。
- 指标可能来自硬件计数器、软件插桩或 launch 属性。一次采集装不下所选指标时，工具会按所用模式多次测量。
- Kernel Replay 在多 pass 时保存可访问的设备内存状态，并在后续 pass 前恢复该 kernel 写入的数据；单 pass 无需保存和恢复。Application Replay 每 pass 重跑应用，需要可匹配的 kernel 执行。Range Replay 重放受支持的 CUDA 调用区间，指标归属于整个区间，而不是逐 kernel；Application Range Replay 则通过重跑应用采集整个区间。

## 流程总览

```mermaid
flowchart LR
  baseline["无 profiler 的基线与系统时间线"] --> selection["筛选热点 kernel 和目标调用"]
  selection --> collection["选 section、指标与重放模式"]
  collection --> passes["GPU 采集：必要时多 pass"]
  passes --> report[".ncu-rep：核对时序与采集条件"]
  report --> diagnosis["按规模、调度、计算与访存分类"]
  diagnosis --> verify["修改后回到无 profiler 基线复验"]
```

源码运行时序图不适用：官方文档给出可使用的 CLI/GUI 和扩展接口，但本次未核实可读的完整 profiler 实现。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

先用相同模型、输入形状、batch、精度和预热条件复现。拿到热点名称后，在离线推理程序中筛选少量调用。下面的 `my_hot_kernel` 与 `./policy_runner` 是占位，`--launch-skip 10` 跳过匹配过滤条件的前十次调用，不是跳过十个完整推理周期。

```bash
ncu --kernel-name 'regex:my_hot_kernel' --launch-skip 10 --launch-count 1 \
    --set basic -o policy_kernel ./policy_runner
ncu --import policy_kernel.ncu-rep --page details
```

先用 basic 集合，按假设补采单独的 section；如果对比结果随重放、时钟限制或缓存清理变化，先解释采集条件，再归因于代码。这里核对了手册和命令选项，未运行 GPU 采集。

## 局限与风险

多次重放、缓存清理与时钟控制会改变观察条件；有跨 kernel 并发或主机协作依赖时，更不能直接拿隔离 kernel 的结果代替完整运行。机器人应在离线转储或无执行器测试台分析 kernel，最后再独立测感知到动作和控制周期超期。GPU 计数器权限或工具版本不匹配时，先按官方支持列表诊断。

## 关联页面

- [CUDA Cores](../concepts/cuda-cores.md) 与 [Tensor Cores](../concepts/tensor-cores.md) — 对照普通算术与矩阵乘加的实际执行路径。

- [NVIDIA CUDA](./nvidia-cuda.md)：对照 stream、kernel 与 GPU 执行模型。
- [TensorRT](./tensorrt.md)：对照引擎构建、推理运行与 kernel 级诊断。
- [NVIDIA Jetson](./nvidia-jetson.md)：按目标板版本确认工具、驱动和计数器支持。
- [VLA 纵深路线](../../roadmap/depth-vla.md)：区分内核、模型推理和动作闭环延迟。

## 参考来源

- [NVIDIA Nsight Compute Documentation（官方入口归档）](../../sources/sites/nvidia-nsight-compute-docs.md)

## 推荐继续阅读

- [Compute Triage Guide](https://docs.nvidia.com/nsight-compute/ComputeTriage/index.html)
- [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)

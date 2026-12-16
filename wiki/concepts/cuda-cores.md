---
type: concept
status: complete
updated: '2026-12-17'
tags: [nvidia, gpu, cuda]
summary: CUDA Core 是 NVIDIA GPU 的常规标量算术执行资源，CUDA 线程按 warp 在 SM 上调度，并非每线程永久绑定一个 CUDA Core。
original:
- ../../sources/sites/nvidia-ampere-cuda-tensor-cores.md
sources:
- ../../sources/sites/nvidia-ampere-cuda-tensor-cores.md
related:
- ./tensor-cores.md
- ../entities/nvidia-cuda.md
- ../entities/nvidia-nsight-compute.md
---

# CUDA 核心 | NVIDIA CUDA Cores

## 一句话定义

CUDA Core 是 NVIDIA GPU 中常规算术通路的执行单元；例如把数组中每一对元素相加。它不是能独立运行程序的 CPU 核，也不是软件中的 CUDA 线程。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
| --- | --- | --- |
| SM | Streaming Multiprocessor | 驻留线程块、调度 warp，并包含多种执行资源 |
| SIMT | Single Instruction, Multiple Threads | 同一 warp 的线程共享指令发射，有各自的寄存器状态 |
| FMA | Fused Multiply-Add | 融合计算乘加，吞吐口径常按两次浮点运算计数 |

## 为什么重要

机器人仿真和策略推理不只做矩阵乘法。状态更新、逐元素奖励、掩码、索引和数据搬运可能由其他管线或访存限制。CUDA 与 Tensor Cores 不是二选一，同一个模型的不同内核甚至同一个内核的不同指令可以使用不同资源。

## 核心机制

线程是软件抽象；硬件按 32 线程的 warp 在 SM 上发射指令，算术、访存及其他指令进入对应管线。以白皮书的 GA10x 为例，每个 SM 四个分区，每区一条 16 路 FP32 专用通路，另一条可做 16 路 FP32 或 INT32。纯 FP32 与混合 FP32/INT32 的峰值不同；不要把 GA10x 配置套到 GA100 或其他代际。

```mermaid
flowchart LR
    grid["CUDA grid 和 thread blocks"] --> sm["SM 驻留线程块"]
    sm --> warp["warp 调度发射指令"]
    warp --> alu["普通标量算术"]
    warp --> mem["加载和存储"]
    warp --> mma["矩阵乘加指令另走 Tensor 路径"]
```

### 官方示例运行时序

```mermaid
sequenceDiagram
    participant H as vectorAdd 主机程序
    participant R as CUDA Runtime
    participant G as vectorAdd GPU kernel
    H->>R: 分配并将 A 和 B 复制到设备
    H->>G: 按 grid / block 启动
    G->>G: 有效索引计算 C 中对应元素
    H->>R: 将 C 复制回主机
    H->>H: 与 CPU 逐元素结果对照
```

图据 NVIDIA CUDA Samples `v13.0`；未实际运行。

## 工程实践

先用 `nvidia-smi --query-gpu=name --format=csv,noheader` 确认型号。NVIDIA 官方资料列出的 **RTX 3070 Laptop GPU 为 5,120 CUDA Cores**；**桌面 RTX 3070 Founders Edition 为 5,888**。用 Nsight Compute 看内核的实际普通算术和访存管线，再判断是否优化访存、线程分歧或指令。

## 局限与风险

规格核数不是活跃线程数，也不能直接换算仿真步速、模型延迟或两代卡的性能比。GPU 时钟、功耗、内存带宽及实际指令组合均会影响吞吐。

## 关联页面

- [Tensor Cores](./tensor-cores.md) · [CUDA 工具链](../entities/nvidia-cuda.md) · [Nsight Compute](../entities/nvidia-nsight-compute.md)

## 参考来源

- [NVIDIA 官方白皮书、编程指南与源码核对](../../sources/sites/nvidia-ampere-cuda-tensor-cores.md)

## 推荐继续阅读

- [Ampere 调优指南](https://docs.nvidia.com/cuda/ampere-tuning-guide/) · [vectorAdd 源码](https://github.com/NVIDIA/cuda-samples/blob/v13.0/Samples/0_Introduction/vectorAdd/vectorAdd.cu)

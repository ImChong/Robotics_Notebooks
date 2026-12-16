---
type: concept
status: complete
updated: '2026-12-17'
tags: [nvidia, gpu, cuda]
summary: Tensor Core 是 NVIDIA GPU 的分块矩阵乘加执行资源；实际使用取决于内核、硬件代际、输入与累加精度以及后端配置。
original:
- ../../sources/sites/nvidia-ampere-cuda-tensor-cores.md
sources:
- ../../sources/sites/nvidia-ampere-cuda-tensor-cores.md
related:
- ./cuda-cores.md
- ../entities/nvidia-cuda.md
- ../entities/nvidia-nsight-compute.md
---

# 张量核心 | NVIDIA Tensor Cores

## 一句话定义

Tensor Core 是 NVIDIA GPU 中执行小块矩阵乘加的专用资源。线性层的矩阵乘法可以走这条路径；仅仅把数据存成张量或 FP16，并不意味着会使用它。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
| --- | --- | --- |
| MMA | Matrix Multiply-Accumulate | 对分块矩阵计算 `D = A×B + C` |
| WMMA | Warp Matrix Multiply-Accumulate | CUDA C++ 的 warp 协作矩阵 API |
| GEMM | General Matrix Multiply | 常见矩阵运算，通常含缩放及累加 |
| TF32 | TensorFloat-32 | 一种 Tensor Core 乘法输入精度，不等同于普通 FP32 算术 |

## 为什么重要

VLA 的投影和 MLP 往往包含较大的 GEMM，而归一化、采样及机器人状态处理不一定走矩阵管线。将 Tensor Core 峰值当作整套推理频率，容易漏掉显存带宽、算子转换和主机提交开销。

## 核心机制

硬件矩阵乘加以小块为单位。以 WMMA 为例，同一 warp 的线程共同加载分散在各线程寄存器中的 fragment，再共同调用 `mma_sync` 并写回。Ampere 可使用 FP16 或 BF16 乘法配 FP32 累加，或用 TF32 配 FP32 累加；具体硬件、指令形状与精度组合须查对应文档。FP32 累加并不能恢复乘法输入已经丢失的精度。

```mermaid
flowchart LR
    input["输入矩阵与精度设定"] --> kernel["库或编译器选择内核"]
    kernel --> check{"支持矩阵指令且选中此路径？"}
    check -->|是| mma["warp 协作分块矩阵乘加"]
    check -->|否| normal["其它可用实现"]
    mma --> store["写回输出"]
    normal --> store
```

### 官方示例运行时序

```mermaid
sequenceDiagram
    participant H as cudaTensorCoreGemm 主机程序
    participant G as compute_gemm 或示例回退内核
    participant W as Warp / WMMA
    H->>G: 复制 FP16 A B 与 FP32 C 后启动内核
    loop K 维分块
        G->>W: load_matrix_sync 准备 fragment
        W->>W: mma_sync 将乘积累加到 FP32
    end
    W-->>G: 写回结果块
    G-->>H: 同步结束并记录用时
```

图据 NVIDIA CUDA Samples `v13.0` 的 WMMA 路径；该示例的低共享内存回退内核也用 WMMA，不是普通 CUDA Core 对照实验。

## 工程实践

用同一 GPU、形状和布局，对照常规精度路径与允许低精度矩阵指令的路径；同时记录输出误差、内核中位时延以及端到端延迟。用 Nsight Compute 的指令统计或 Tensor 指标确认实际路径，再看 DRAM 带宽是否限制速度。batch=1 不应套用大矩阵吞吐结果。

## 局限与风险

NVIDIA 白皮书中桌面 RTX 3070 FE 的 184 个第三代 Tensor Cores 不能与其 5,888 CUDA Cores 按数量相除比较，也不能外推到 Laptop GPU。分清输入精度、累加精度、稠密与结构化稀疏峰值；无实测不写倍速。

## 关联页面

- [CUDA Cores](./cuda-cores.md) · [CUDA 工具链](../entities/nvidia-cuda.md) · [Nsight Compute](../entities/nvidia-nsight-compute.md)

## 参考来源

- [NVIDIA 官方编程及架构文档、样例核对](../../sources/sites/nvidia-ampere-cuda-tensor-cores.md)

## 推荐继续阅读

- [CUDA Warp Matrix Functions](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-matrix-functions) · [cudaTensorCoreGemm 源码](https://github.com/NVIDIA/cuda-samples/blob/v13.0/Samples/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu)

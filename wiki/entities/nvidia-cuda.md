---
type: entity
title: NVIDIA CUDA
date: 2026-09-28
tags: [framework, gpu, cuda, nvidia, deployment, jetson]
status: complete
summary: "NVIDIA CUDA 是 GPU 并行计算平台与工具链：编程模型、NVCC/runtime、数学库与 Nsight；TensorRT、Warp、Isaac 与 JetPack 机载栈均建立在其驱动+CTK 版本对齐之上。"
updated: 2026-12-08
related:
  - ./tensorrt.md
  - ./nvidia-warp.md
  - ./nvidia-jetson.md
  - ./gpu-unlock.md
  - ./curobo.md
  - ../comparisons/robot-policy-deployment-dev-board-selection.md
  - ../queries/vla-deployment-guide.md
original: ../../sources/sites/nvidia-cuda-minor-version-compatibility.md
sources:
  - ../../sources/sites/nvidia-cuda-minor-version-compatibility.md
  - ../../sources/sites/nvidia-cuda-toolkit-docs.md
  - ../../sources/repos/cuda-samples.md
  - ../../sources/sites/gpu-unlock.md
---

# NVIDIA CUDA

**CUDA**（Compute Unified Device Architecture）是 NVIDIA 的 **GPU 并行计算平台与编程模型**：开发者用 CUDA C++/Python 等编写 **kernel**，经 **NVCC / NVRTC** 编译，由 **CUDA Runtime（cudart）** 在 GPU 上调度执行。机器人研究与工程中，往往不必手写大量 CUDA kernel，但 **驱动版本、JetPack 捆绑的 CTK、Stream/Graph 语义** 决定了 [TensorRT](./tensorrt.md)、[Warp](./nvidia-warp.md)、PyTorch、Isaac 等栈能否 **稳定低延迟** 跑在 Orin/Thor/dGPU 上。

## 一句话定义

**NVIDIA GPU 上的并行计算平台与编程模型**：CUDA 应用通过驱动和运行时执行 GPU 任务，工具包提供编译器、库和分析工具。CUDA 不是操作系统，应用使用的运行时也不一定来自系统安装的 Toolkit。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CUDA | Compute Unified Device Architecture | NVIDIA GPU 并行平台与 API |
| CTK | CUDA Toolkit | 编译器、runtime、库与 Nsight 工具包 |
| NVCC | NVIDIA CUDA Compiler | 主机端编译 CUDA C++ 的编译器驱动 |
| NVRTC | NVIDIA Runtime Compilation | 运行时编译 CUDA 源码 |
| cudart | CUDA Runtime API | 内存、stream、launch、Graph 等运行时 |
| CUPTI | CUDA Profiling Tools Interface | Nsight 等 profiler 的底层接口 |
| H2D / D2H | Host-to-Device / Device-to-Host | CPU 与 GPU 间数据搬运 |
| SM | Streaming Multiprocessor | GPU 上执行 kernel 的计算单元 |

## 为什么重要

- **机器人 NVIDIA 栈的公共地基**：[TensorRT](./tensorrt.md) engine、[cuRobo](./curobo.md) 运动规划、[NVIDIA Warp](./nvidia-warp.md) JIT kernel、Isaac Sim/Lab 与多数 PyTorch CUDA 扩展，最终都落到 **cudart + 驱动**。
- **机载延迟工具箱**：官方 [CUDA Graph](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html) 把重复 launch 序列 capture 成单图，降低 **batch=1** 控制环开销——与 [VLA 部署指南](../queries/vla-deployment-guide.md) 中 **CUDA Graph** 优化叙事（如 [APXInf](./apxinf.md)、[ReflexVLA](./paper-reflexvla.md)）同向。
- **版本矩阵是工程门禁**：官方将 **Toolkit 所用的驱动分支**与**同一大版本内的最低兼容驱动**分开列出。Jetson 须以 [JetPack](./nvidia-jetson.md) 文档为准，不能假设与工作站 CTK 混装。

## 核心原理（官方编程模型）

1. **Host / Device 异构**：CPU 编排；GPU 执行并行 kernel（grid → block → thread）。
2. **内存空间**：Global、Shared、Constant、Local；机器人 pipeline 常见 **pinned host memory** + **async copy** 与计算 overlap（Best Practices Guide §10.1）。
3. **Stream**：同一 device 上操作队列；多 stream 可 overlap kernel 与 H2D/D2H（控制环与 RL 采样/学习并发时相关）。
4. **CUDA Graph**：capture 重复 subgraph，减少 launch 开销；适合固定拓扑的感知/策略推理环。
5. **库与工具链**：cuBLAS/cuFFT/cuSPARSE 等；[Nsight Systems](./nvidia-nsight-systems.md) 用 CPU/GPU 时间线定位瓶颈，Nsight Compute 再深入单个 kernel。

```mermaid
flowchart LR
  host[Host CPU<br/>ROS / Python 编排]
  h2d[Pinned H2D / Streams]
  kern[CUDA Kernels<br/>自定义 / 库 / TRT / Torch]
  d2h[D2H 或 device-only 输出]
  host --> h2d --> kern --> d2h
  kern -.->|重复环可 capture| capGraph[CUDA Graph]
  capGraph --> kern
```

## 工程实践

| 场景 | 做法 |
|------|------|
| **工作站训练 + Jetson 部署** | 训练侧 CTK 可以较新；机载以 **JetPack 锁定 CUDA** 为准，在目标板编译 TRT engine / 自定义扩展 |
| **查驱动是否够新** | 分别记录 GPU 型号与计算能力、驱动版本、应用实际加载的 Runtime、构建时 Toolkit。按 [CUDA Compatibility Guide](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) 和目标平台发布说明核对，不只看 `nvidia-smi` 的 CUDA Version |
| **Linux 新装 CTK** | 13.4+ **单独安装驱动**；勿假设 runfile 仍捆绑 driver |
| **低延迟 VLA / 策略** | 固定 input shape → 考虑 **CUDA Graph** + Nsight 验证 launch gap；见 Best Practices「Assess → Deploy」 |
| **调试数值** | sim2real 敏感算子注意 **FP32 非结合律**（Best Practices §7.3） |
| **评估非官方 speed-select 工具** | [GPU Unlock](./gpu-unlock.md) 的寄存器级吞吐、GEMM 与完整推理数据分层判断；不能把指令微基准当作应用加速 |
| **学习路径** | 读 Programming Guide Part 1–2 → 跑 [`cuda-samples`](https://github.com/NVIDIA/cuda-samples) 对照 → 用 Nsight  profile 自己的 ONNX/TRT 环 |

### 机载部署：先验证兼容，再测闭环

1. **分清三个版本**：`nvidia-smi` 如可用，其 CUDA Version 表示该驱动报告的 CUDA 支持版本；`nvcc --version` 显示 PATH 中编译器的版本；应用选中的运行时可在应用环境中用 `cudaRuntimeGetVersion` 查询。官方示例中，驱动报告 13.0 而 `deviceQuery` 运行时为 13.4，二者并不矛盾。
2. **检查目标构建产物**：官方表格的 CUDA 13.x 最低驱动分支为 R580；这不是对每个 13.x 新特性的保证。依赖较新驱动特性或较新 PTX 即时编译的应用，不能仅凭最低分支判定可运行。验证目标 GPU 的机器码目标、容器或框架内的 CUDA 库，再用实际模型做一次推理检查。Jetson 另外核对 JetPack／Jetson Linux 的支持矩阵。
3. **拆开计时口径**：同一 stream 上用 CUDA event 包住需要测量的 GPU 工作，明确区间是否含 H2D/D2H；用主机单调时钟单独记录从观测到动作发布的完整时延。固定 batch、输入形状和功耗模式，预热后报告 p50/p95/p99 与超期次数。CUDA Graph 或多 stream 能否改善长尾，要用同条件的对照实测，不能拿 GPU event 的时间替代闭环时间。

[官方 deviceQuery 源码](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/1_Utilities/deviceQuery/deviceQuery.cpp) 的执行顺序如下。它用于枚举设备与核对版本，排查时应同时确认设备数大于零；`PASS` 不意味着模型已运行或满足控制周期。

## 源码运行时序图

> 源码依据：[`NVIDIA/cuda-samples@0ec046d5`](https://github.com/NVIDIA/cuda-samples/tree/0ec046d5) `cpp/1_Utilities/deviceQuery/deviceQuery.cpp`（与 `CUDA Toolkit` 驱动/运行时兼容性检查对齐）。

```mermaid
sequenceDiagram
  participant App as deviceQuery
  participant RT as CUDA Runtime
  App->>RT: cudaGetDeviceCount
  alt 枚举 API 返回错误
    RT-->>App: 错误码
    Note over App: 打印错误，退出失败
  else 枚举成功
    RT-->>App: 设备数
    loop 每个可见 CUDA 设备
      App->>RT: cudaSetDevice / cudaGetDeviceProperties
      App->>RT: cudaDriverGetVersion / cudaRuntimeGetVersion
      RT-->>App: 属性和版本
    end
    Note over App: 输出诊断信息，无模型推理
  end
```

## 局限与风险

- **平台绑定**：CUDA 仅 NVIDIA GPU；跨厂商需 ORT/MNN/ROCm 等另一条栈（见 [UniLab](./unilab.md) 对非 CUDA 训练的叙事）。
- **「装了 PyTorch CUDA 版 = 环境完整」**：缺 **匹配驱动** 或 **CTK 头文件/版本** 时，自定义扩展编译或 TRT build 仍会失败。
- **CTK 与 JetPack 混用**：Thor **SBSA + CUDA 13** 与 Orin 安装器不同；须跟官方 Jetson 升级教程，而非仅 `apt install cuda`。
- **过度手写 kernel**：多数机器人团队应优先框架与 TRT；CUDA 文档价值在 **理解瓶颈与版本**，而非全面 kernel 开发。

## 关联页面
- [AMDA](./amda.md)：第三方 AMD GPU 用户态兼容栈，仅覆盖经验证的 CUDA 程序与接口，不是官方 CUDA 后端。

- [NVIDIA cuGeo 地理空间处理库](./nvidia-cugeo.md) — CUDA 加速的矢量空间 SQL、坐标转换和栅格处理。

- [TensorRT](./tensorrt.md) — 建立在 CUDA 上的推理编译/runtime
- [NVIDIA Warp](./nvidia-warp.md) — Python JIT 到 CUDA kernel
- [NVIDIA Jetson](./nvidia-jetson.md) — JetPack 捆绑 CUDA 的机载平台
- [GPU Unlock](./gpu-unlock.md) — 非官方预驱动 speed-select 配置与实测边界
- [cuRobo](./curobo.md) — CUDA 端到端运动规划示例
- [机器人运控开发板选型（按策略网络模型）](../comparisons/robot-policy-deployment-dev-board-selection.md)
- [VLA 部署指南](../queries/vla-deployment-guide.md)
- [AI Model Inference and Serving · AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)：对照 AI 模型推理与服务部署方法，理解 CUDA Graph 与多 Stream 调度如何降低机载策略推理延迟。
- [Robot Software System Integration · 机器人软件系统集成](../methods/robot-software-integration.md)：参考机器人软件系统集成框架，核对底层 CUDA 驱动、工具链版本与上层感知及控制模块的运行时对齐。

## 参考来源

- [CUDA Minor Version Compatibility（NVIDIA 官方原文）](../../sources/sites/nvidia-cuda-minor-version-compatibility.md)
- [NVIDIA CUDA Toolkit 官方文档（一手资料）](../../sources/sites/nvidia-cuda-toolkit-docs.md)
- [NVIDIA/cuda-samples（官方示例仓库）](../../sources/repos/cuda-samples.md)
- [GPU Unlock 项目入口](../../sources/sites/gpu-unlock.md)

## 推荐继续阅读

- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)
- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [CUDA Toolkit Release Notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)
- [CUDA Toolkit 产品页与 Jetson 升级教程](https://developer.nvidia.com/cuda-toolkit)

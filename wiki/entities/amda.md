---
type: entity
project_id: amda
code: https://github.com/cleett/amda
tags: [gpu, cuda, rust, inference]
status: complete
updated: 2026-12-20
summary: "AMDA 用 Rust 实现 CUDA 用户态兼容层、PTX 编译和 AMD GPU 队列调度；不依赖 ROCm 用户态库，但需要 Linux AMDGPU/KFD 驱动。"
original:
  - ../../sources/repos/amda.md
sources:
  - ../../sources/repos/amda.md
related:
  - ./nvidia-cuda.md
  - ./rust-language.md
  - ../methods/ai-model-serving-inference.md
  - ../methods/ai-benchmark-evaluation.md
---

# AMDA：面向 AMD GPU 的 CUDA 兼容计算栈 / CUDA-Compatible Compute Stack for AMD GPUs

## 一句话定义

AMDA 让部分已有 CUDA 应用在不改应用二进制的情况下，加载 AMDA 的兼容库，经 Linux AMDGPU/KFD 把可支持的计算提交给 AMD GPU，而不是在 AMD 卡上执行 NVIDIA 机器码。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| ABI | Application Binary Interface | 已编译应用加载库、调用符号时遵守的二进制约定 |
| PTX | Parallel Thread Execution | NVIDIA 的虚拟指令集，是部分内核的可翻译输入 |
| HSA | Heterogeneous System Architecture | KFD 路径所使用的异构计算接口体系 |
| AQL | Architected Queuing Language | GPU 工作队列所使用的数据包格式 |
| JIT | Just-in-Time Compilation | 运行时编译 |

## 为什么重要

跨厂商迁移不只有「把 CUDA 源码改写成 HIP」一条路。AMDA 把兼容边界放在动态库和内核加载处，可以用来研究哪些现有推理程序能沿用构建产物。替换动态库不代表所有符号、数据类型和内核都能运行。

## 核心原理

- 兼容库接住 CUDA Driver/Runtime 调用，以及实现范围内的 cuBLAS、NCCL 和 NVML 等调用。运行时维护内存、流、事件与图。
- 模块加载器可接受 PTX、含可用 PTX 的 fatbin 或适配目标的 AMD 代码对象。编译器能直接生成 AMD 指令；优化路径可选用外部 LLVM 工具，而从 `.cu` 源码编译的入口依赖 Clang。仅含 NVIDIA SASS 的任意设备二进制不属于这个 PTX/HSACO 路径。
- GPU 执行经 `/dev/kfd`、DRM render node 和 HSA AQL 队列；不用 ROCm 用户态库不等于不用内核驱动。MockBackend 可做离线检查，不能替代真卡验证。

```mermaid
flowchart LR
    A["动态链接的 CUDA 应用"] --> B["AMDA ABI 兼容库"]
    B --> C["内存 流 事件与图"]
    B --> D["模块加载：PTX 或 AMD 代码对象"]
    D --> E["编译或复用目标 AMD 代码"]
    E --> C
    C --> F["KFD 和 AQL 队列"]
    F --> G["AMD GPU"]
```

## 运行时序

按固定版本的普通 CUDA Driver 加载与非图捕获提交路径整理；不是测得的跟踪日志。

```mermaid
sequenceDiagram
    participant W as amda-run
    participant A as CUDA 应用
    participant S as libamda_cuda
    participant R as AMDA Context
    participant G as KFD AQL 队列
    W->>A: 设置本进程库搜索路径并 exec
    A->>S: cuModuleLoadData
    S->>R: load_module 选择加载或编译
    A->>S: cuLaunchKernel
    S->>R: launch_kernel 提交网格和参数
    R->>G: 写入 dispatch 包并通知 GPU
```

## 工程实践

先固定显卡 ISA、内核、应用二进制、库版本和模型。先做向量加法并对照结果，再测真实的推理链路，分别记录冷启动、预填充、解码和显存。作者在单张 MI300X 上报告了指定 CUDA nightly PyTorch、Triton 和 vLLM 组合跑通小模型服务；这不是对全部版本、模型与多卡模式的保证。

作者在同一台 8×MI300X 上报告 4 KiB FP16 AllReduce 为 18.97 µs，对照 180.14 µs；128 MiB 测的是 275.95 对 269.19 GB/s。小消息的约 9.5 倍不能外推到大消息或整模型；同报告的 27B 八卡数据并行解码是 724.6 对 728.4 tok/s（各 GPU 吞吐之和）。

## 局限与风险

- CDNA3 的作者真机报告、个别 RDNA3/3.5 的社区测试、离线编译是不同证据。RDNA4 报告中 demo 通过不等于 llama.cpp 输出正确；M10 单卡服务结果也不是八卡 vLLM 张量并行验证。
- 仓库核心是 Apache-2.0；项目将跨节点 RDMA 和集群编排列为仓库之外的商业扩展。第三方应用及模型许可证不随之改变。
- 本条目核对的是源码和作者报告，未在 AMD 卡上运行。不能把它当作 RTX 3070 的替代后端，也不能据此认定 Isaac Lab、TensorRT 或机器人策略已兼容。

## 结论

把 AMDA 当作有真机证据的 CUDA 兼容实现，而不是完整 CUDA 替代品。选型是否成立，取决于目标应用的模块能否加载、结果能否对齐，以及在同一配置下是否有可重复的性能收益。

## 关联页面

- [NVIDIA CUDA](./nvidia-cuda.md)：对照官方 CUDA 栈与第三方 ABI 兼容层。
- [Rust](./rust-language.md)：区分 Rust 实现与系统驱动依赖。
- [AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)
- [AI 基准评估](../methods/ai-benchmark-evaluation.md)

## 参考来源

- [AMDA 官方文档、源码和硬件报告归档](../../sources/repos/amda.md)

## 推荐继续阅读

先读 [AMDA 的硬件测试指南](https://github.com/cleett/amda/blob/735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea/docs/HARDWARE_TESTING.md)，对照自己的 ISA 和目标工作负载，再决定复现哪组作者测试。

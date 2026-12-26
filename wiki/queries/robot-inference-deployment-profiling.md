---
type: query
title: "Robot Inference Deployment and GPU Profiling · 机器人低延迟推理与 GPU 排障速查"
tags: [deployment, inference, cuda, gpu, profiling, latency, nvidia]
status: complete
updated: 2026-12-26
summary: "从 PyTorch Eager、torch.compile 到 ONNX/TensorRT 的部署选型，区分 DRIVE 与 Tesla 公开证据，按 Batch=1、Roofline 和 Nsight 工作流诊断机器人推理。"
original:
  - ../../sources/sites/nvidia-gpu-performance-background.md
sources:
  - ../../sources/sites/nvidia-gpu-performance-background.md
  - ../../sources/sites/robot-inference-deployment-primary-references.md
related:
  - ../entities/paper-embodiedperf.md
  - ../entities/pytorch.md
  - ../entities/onnx.md
  - ../entities/tensorrt.md
  - ../methods/ai-model-serving-inference.md
  - ../formalizations/control-loop-latency-modeling.md
  - ./vla-deployment-guide.md
---

# Robot Inference Deployment and GPU Profiling · 机器人低延迟推理与 GPU 排障速查

> **Query 产物**：面向机器人部署中「如何选择推理运行时，并定位端到端延迟」的问题整理。

先测目标板上的业务延迟，再决定是减少主机派发、换推理后端，还是优化某个 CUDA kernel。部署格式、运行时、性能测量和功能安全是不同的问题。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
|---|---|---|
| AOT | Ahead of Time | 预先编译；不等于硬实时 |
| IR | Intermediate Representation | 可交换或用于编译的模型表示 |
| EP | Execution Provider | ONNX Runtime 分配子图的执行后端 |
| DLA / NNA | Deep Learning Accelerator / Neural Network Accelerator | 不同平台上的神经网络加速硬件 |
| NVTX | NVIDIA Tools Extension | 标注前处理、推理及动作下发等业务区间 |

## 0. 多频率机器人系统的测量合同

[EmbodiedPerf](../entities/paper-embodiedperf.md) 的约束是分开测请求 latency 与 release-to-output response，并将 skipped 计入 scheduled 分母；50 Hz 时不能仅凭完成请求 P99 <20ms 判定整环按时。固定模型及动作周期后，对比 standalone 与共享 GPU，同时报告高层/低层完成率、迟到和任务结果。

## 1. PyTorch Eager 与图编译

[PyTorch](../entities/pytorch.md) Eager 按 Python 执行流调用张量算子，便于调试动态逻辑。CUDA 工作通常异步提交，Python 调用返回不等同于 GPU 执行结束。torch.compile 的 TorchDynamo 捕获 FX 子图，默认交给 TorchInductor；默认配置遇到图中断可在 Python 执行未捕获部分后继续捕获，守卫失效则可能触发重编译。官方 AOT 入口 .aot_compile() 不支持 graph break，也不应与 torch.export/AOTInductor 的交付产物混用。

把预处理、日志和 I/O 与稳定的模型热路径分开测，并报告冷启动与暖机后时延。[ASPLOS 2024 论文](https://doi.org/10.1145/3620665.3640366)摘要报告 A100、180 多个模型的推理/训练加速几何平均分别为 2.27×/1.41×，并非机器人单请求可复现的倍率。

## 2. ONNX 与 TensorRT：分别验收图和引擎

| 对象 | 交付物 | 工程验证 |
|---|---|---|
| [ONNX](../entities/onnx.md) | 标准化计算图、算子集和权重 | 用目标 opset、实际输入形状和一致的预处理对拍输出；不是可保证高性能的后端。 |
| ONNX Runtime + EP | 统一 API 与分配给不同后端的子图 | 对照实际分图结果；可注册 CUDA EP 接管 TensorRT EP 不支持且 CUDA EP 支持的节点，不能默认全部回退到 GPU。 |
| [TensorRT](../entities/tensorrt.md) | 针对目标平台构建的序列化 plan | 查精度、形状 profile、tactic、缓存与兼容模式；版本、硬件或输入变化后复测数值和尾延迟。 |

层融合可以减少中间张量的全局搬运或启动次数，不意味着中间结果都驻留片上。CUDA Graph 主要降低重复派发开销，不保证把 kernel 变快。参见[运行时选型](../comparisons/onnxruntime-vs-mnn-vs-tensorrt.md)。

## 3. DRIVE 与 Tesla：不从公开硬件反推量产格式

**NVIDIA DRIVE**：TensorRT 是公开部署路径之一，ONNX 是可选的上游图资产。NvSciBuf 用于协商和共享兼容缓冲区，NvSciSync 用于跨组件同步；全链路是否零拷贝仍需验证。DLA 支持和 GPU 回退取决于 SoC、目标 OS、TensorRT 发行包与设置，不做全平台承诺。生成 engine 或采用安全相关组件，不等同于应用具备 ISO 26262 / ASIL 合规证明。

**Tesla**：[2019 年 Hot Chips 原始讲稿](https://old.hotchips.org/hc31/HC31_2.3_Tesla_Hotchips_ppt_Final_0817.pdf)披露双 SoC 冗余，每颗 SoC 有两个 NNA，每个 NNA 配 32 MB SRAM；Batch=1 是该代设计目标。可以比较片上数据复用和专用硬件的取舍，但不能据此推定更新硬件内部编译器、封装格式或当前车企产线惯例。

## 4. Batch=1 与 Roofline：上界不是诊断结果

Batch=1 表示批维只有一个样本；一个样本仍可包含多相机、多帧历史，也可以预测动作块。单台机器人不必等待凑批，但策略推理频率也不是伺服环频率；4096 个仿真环境不等于训练 minibatch 一定是 4096。

取算术强度 I = FLOPs / bytes，理想吞吐上界为 min(P_peak, B_peak × I)，相应理想耗时下界为 max(FLOPs / P_peak, bytes / B_peak)。精度、算力口径和内存层级须一致。带宽与算力都没打满时，还应考虑工作量、提交开销和依赖等待。

[NVIDIA 指南表 1](../../sources/sites/nvidia-gpu-performance-background.md)的 V100 FP16 全连接例子（1024 输入、4096 输出）在 batch=1 时约 1 FLOP/B，batch=512 时约 315 FLOP/B。它说明权重复用为何重要，不证明所有 batch=1 都受 DRAM 带宽限制。

## 5. Nsight：先找哪段慢，再看为什么

```mermaid
flowchart LR
  base["目标板无采集基线：记录 p50 / p95 / p99 与超期"] --> system["nsys：CPU、CUDA API、拷贝、GPU 时间线"]
  system --> host["核对队列、I/O、主机派发或同步"]
  system --> kernel["确认热点 kernel 后用 ncu"]
  kernel --> metrics["检查吞吐、分层带宽与发射"]
  host --> verify["在相同条件下无采集复验闭环"]
  metrics --> verify
```

1. 用 [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) 和 NVTX 区分采集、前处理、拷贝、设备执行和动作下发，再用统一时钟测[完整控制链路](../formalizations/control-loop-latency-modeling.md)。
2. 用 [Nsight Compute](https://docs.nvidia.com/nsight-compute/ComputeTriage/index.html) 对少数热点看 SOL、Roofline 与 Warp State。Long Scoreboard 是长延迟数据依赖信号，不能单独证明 DRAM 带宽饱和。
3. 计数器重放、缓存清理、时钟限制和插桩可能改变时序。固定软件版本、输入 shape、batch、功耗模式与预热，最终在关闭 profiler 后复测尾延迟、超期、输出误差和任务成功率。本页为证据归纳，未跑 GPU 或整机基准。

## 关联页面

- [VLA 真机部署指南](./vla-deployment-guide.md)：动作块、异步、控制执行与工程验收。
- [AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)：模型、引擎与应用接口。
- [Sim2Real 纵深路线](../../roadmap/depth-sim2real.md)：按验证层级区分仿真、机载运行和完整控制闭环。

## 参考来源

- [五组一手资料索引](../../sources/sites/robot-inference-deployment-primary-references.md)
- [NVIDIA GPU 性能基础原文归档](../../sources/sites/nvidia-gpu-performance-background.md)

## 推荐继续阅读

- [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
- [NVIDIA TensorRT Support Matrix](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html)

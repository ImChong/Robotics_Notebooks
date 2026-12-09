---
type: entity
project_id: nvidia-triton-inference-server
tags: [nvidia, inference-serving, gpu, model-serving, tensorrt]
status: complete
updated: 2026-12-10
project: https://developer.nvidia.com/triton-inference-server
code: https://github.com/triton-inference-server/server
summary: "NVIDIA Triton Inference Server 管理推理请求、模型版本、调度与实例，调用 TensorRT 等后端执行模型；批处理与机器人闭环时延必须分开验收。"
original:
  - ../../sources/sites/nvidia-triton-inference-server-docs.md
  - ../../sources/repos/nvidia-triton-inference-server.md
sources:
  - ../../sources/sites/nvidia-triton-inference-server-docs.md
  - ../../sources/repos/nvidia-triton-inference-server.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/action-chunking.md
  - ./tensorrt.md
  - ../../roadmap/depth-vla.md
---

# NVIDIA Triton Inference Server / NVIDIA Triton 推理服务

## 一句话定义

Triton 是推理服务层：从模型仓库加载版本，经 HTTP、gRPC 或进程内 API 接收张量，再调度到 TensorRT、ONNX Runtime 等后端。TensorRT 是可选执行后端，Triton 不是编译 GPU kernel 的 Triton 语言。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| gRPC | gRPC Remote Procedure Calls | 远程张量请求协议之一 |
| ONNX | Open Neural Network Exchange | 模型交换格式，ONNX Runtime 是其执行后端之一 |
| SLO | Service Level Objective | 如策略服务 p99 截止时间 |
| IPC | Inter-Process Communication | 共享内存等传输路径，受平台限制 |

## 为什么重要

推理后端快，不代表相机到执行器快。把模型 I/O、工作队列和实例数放进统一服务，可以测出迟缓发生在传输、排队还是计算；代价是引入进程边界和调度延迟。所属机构：NVIDIA。

## 核心机制

- **模型仓库与版本。** 模型目录下至少写一个数字版本目录；`config.pbtxt` 定义后端、张量契约和调度等，部分后端支持自动补全。部署时固定模型版本、预后处理及镜像，不能仅固定 ONNX 文件。
- **分批和实例是两个旋钮。** 动态批处理将相容的无状态请求合并交给模型实例，非零合批等待可提升吞吐，却不是总排队上限；要维护服务端序列状态则用 Sequence Batcher，让同一序列留在同一实例。输入形状与后端支持必须另查。
- **更新分模式。** 默认 NONE 在启动时加载仓库，不响应运行中变更；EXPLICIT 通过显式加载操作；POLL 观察变化。生产回退需验证已加载版本与 readiness，不能把仓库改名当原子切换。

```mermaid
flowchart LR
  client["请求客户端"] --> front["HTTP / gRPC / 进程内 C API"]
  repo["模型仓库：config 与数字版本"] --> sched["按模型调度"]
  front --> sched
  sched --> instance["可用的模型实例"]
  instance --> backend["TensorRT / ONNX Runtime 等后端"]
  backend --> response["响应与服务指标"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant C as gRPC 客户端
  participant G as ModelInferHandler
  participant A as core C API
  participant S as 模型 Scheduler
  participant R as RateLimiter 与 Payload
  participant B as Backend instance
  C->>G: unary ModelInfer
  G->>A: 注册响应回调并提交 ServerInferAsync
  A->>A: PrepareForInference → InferAsync → InferenceRequest.Run
  A->>S: Model.Enqueue
  S->>R: 动态批处理组合请求后 EnqueuePayload
  R->>B: Payload.Execute → Instance.Schedule
  B->>B: 调用后端 ModelInstanceExecute
  B-->>G: 异步响应回调
  G-->>C: 推理结果
```

图限定于 r26.11 常规 unary gRPC、启用动态合批且未命中缓存；不推广到流式或序列后端。[源码快照与函数定位](../../sources/repos/nvidia-triton-inference-server.md)。

## 工程实践

1. **先测单机器人。** 固定输入形状、模型版本、后端和设备，从单并发、无额外合批等待测起，再增加并发与实例。比较吞吐和 p50/p95/p99，热身后记录超时、显存和过期动作。
2. **分别打点。** 将相机采集、预处理、RPC、服务端队列、后端输入/推理/输出及动作提交分开记录。服务端 `nv_inference_*_duration_us` 默认是累计值，不能直接当分位数；客户端测到输出也不等于机器人已执行。
3. **把高频控制留在本机。** 对动作块验证截止时间、生成戳和过期处理。只有同一模型有多条并发请求且尾延迟仍在预算内才值得合批；单机器人低频请求为等 batch 加时可能适得其反。
4. **从官方 Quickstart 验证 I/O。** 版本用 [发布说明](https://docs.nvidia.com/deeplearning/triton-inference-server/release-notes/rel-26-11.html) 和兼容矩阵核对；在目标 Jetson 上另查 JetPack/Jetson 专用支持，不拿 ARM SBSA 当兼容保证。本次未部署服务或实测。

## 局限与风险

- 动态 batch 不等于大模型后端的 token 级 continuous batching；模型状态和特殊调度能力取决于后端与版本。
- 合批等待、设备争用、网络和客户端缓存都能放大尾延迟；服务接口不提供机器人硬实时或安全认证。
- 开放网络前先确认所需访问控制、模型仓库权限与部署边界；避免把模型管理接口直接暴露到不信任网络。

## 关联页面

- [模型推理与服务](../methods/ai-model-serving-inference.md)：吞吐、尾延迟和队列设计。
- [动作分块](../methods/action-chunking.md)：动作输出窗口和控制时序，不是服务器批次。
- [TensorRT](./tensorrt.md)：对照引擎侧优化与服务侧调度。
- [VLA 纵深 Stage 4](../../roadmap/depth-vla.md)：策略远程部署与本机控制的边界。

## 参考来源

- [NVIDIA 官方技术文档归档](../../sources/sites/nvidia-triton-inference-server-docs.md)
- [server/core 官方源码归档](../../sources/repos/nvidia-triton-inference-server.md)

## 推荐继续阅读

- [NVIDIA Quickstart](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/getting_started/quickstart.html)
- [动态合批与模型并发示例](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/tutorials/Conceptual_Guide/Part_2-improving_resource_utilization/README.html)

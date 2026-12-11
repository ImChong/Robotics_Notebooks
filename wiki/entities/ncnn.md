---
type: entity
status: complete
title: ncnn
date: 2026-06-25
tags: [framework, deployment, ncnn, inference, mobile, edge-ai, tencent]
sources:
  - ../../sources/repos/ncnn-official.md
original: ../../sources/repos/ncnn-official.md
summary: "ncnn 是腾讯开源的零依赖移动端推理框架，深度优化 ARM CPU 与 Vulkan GPU，经 pnnx 从 ONNX/PyTorch 转换，适合机器人机载视觉等资源极紧的 CNN 感知。"
updated: 2026-12-11
---

# ncnn

**ncnn** 是 **腾讯** 开源的 **高性能神经网络推理框架**，自设计之初面向 **手机与嵌入式**。它以 **纯 C++** 实现、**无第三方运行时依赖**（不依赖 BLAS/NNPACK），在 **ARM NEON** 与 **Vulkan GPU** 上深度优化，通过 **pnnx** 等工具从 **PyTorch / ONNX** 转入 `.param` + `.bin` 模型。在机器人语境中，ncnn 适合 **ARM 机载视觉、检测/分割等 CNN 感知**；人形 **高频全身策略** 本库更多见 [ONNX Runtime](./onnxruntime.md) / [TensorRT](./tensorrt.md)。

## 一句话定义

**零依赖的移动/嵌入式 CNN 推理引擎**：极小 footprint，把检测/分割类模型塞进 ARM 板卡。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ncnn | （项目名，无展开官方全称） | 腾讯移动端推理框架 |
| ONNX | Open Neural Network Exchange | pnnx 常见上游格式 |
| ARM | Advanced RISC Machine | 主要优化目标 ISA |
| NEON | ARM SIMD 扩展 | CPU 向量化加速 |
| Vulkan | Vulkan API | ncnn GPU 加速后端 |
| INT8 | 8-bit Integer Quantization | 支持的量化推理路径 |
| CNN | Convolutional Neural Network | 历史主战场；现亦支持更广图结构 |
| YOLO | You Only Look Once | 社区常用 ncnn 部署的检测族 |

## 为什么重要？

- **极轻依赖**：适合 **无法携带庞大 CUDA/ORT 运行时** 的嵌入式视觉节点。
- **ARM 感知成熟**：YOLO 系、RetinaFace、NanoDet 等有大量 ncnn 社区实践。
- **与 MNN 对照**：同属国内移动推理生态；ncnn 强调 **零依赖**，[MNN](./mnn.md) 强调 **阿里生产规模 + LLM 扩展**。
- **腾讯系生产验证**：微信、QQ 等大规模线上使用。

## 核心原理

1. **模型格式**：`.param`（网络拓扑与层参数）+ `.bin`（二进制权重）；支持内存直加载。
2. **模型转换**：**pnnx**（PyTorch/ONNX → ncnn）为主力转换器；同时兼容遗留转换路径。
3. **跨后端算子执行**：纯 C++ 实现无第三方运行时依赖，按算子分派到 ARM NEON/多核 CPU 或 Vulkan GPU 管线。
4. **量化与自定义层**：支持 fp16/int8 推理、多输入多分支计算图及自定义算子扩展。

```mermaid
flowchart LR
    Upstream["上游训练模型 (PyTorch / ONNX)"] --> Convert["pnnx 模型转换"]
    Convert --> Format["ncnn 模型文件 (.param 结构 + .bin 权重)"]
    Format --> Engine["零依赖纯 C++ 推理引擎 (fp16 / int8 量化)"]
    Engine --> CPU["ARM NEON CPU 后端"]
    Engine --> GPU["Vulkan GPU 后端"]
    CPU & GPU --> Edge["机器人机载视觉感知 (检测 / 分割等 CNN 任务)"]
```

## 工程实践

- **推荐转换管线（`Tencent/ncnn @ 3c87e84` `README.md` 与 `examples/yolov8.cpp`）**：先用 `pnnx` 导出 `.ncnn.param` / `.ncnn.bin`，再经 C++ `ncnn::Net` 加载推理，避免在嵌入式节点引入 PyTorch/ONNX Runtime 依赖。
- **感知 vs 控制分工**：机载 **球体/障碍/人检测** 可在 ARM 视觉协处理器上跑 ncnn；**50 Hz 全身控制策略** 仍优先评估 [ONNX Runtime](./onnxruntime.md) / [TensorRT](./tensorrt.md)。
- **与 [RF-DETR](./rf-detr.md) 对照**：论文栈偏 ONNX→TensorRT；ncnn 为 **更弱算力 ARM** 节点提供轻量备选。

## 源码运行时序图

以下时序基于 `Tencent/ncnn @ 3c87e84` 中 `examples/yolov8.cpp`（`detect_yolov8`）与 `src/net.cpp` 梳理实际 C++ 推理调用链路：

```mermaid
sequenceDiagram
    autonumber
    participant App as 视觉示例 (examples/yolov8.cpp)
    participant Net as ncnn::Net (src/net.cpp)
    participant Ex as ncnn::Extractor
    participant Backend as CPU / Vulkan GPU 后端

    App->>App: yolov8.opt.use_vulkan_compute = true
    App->>Net: load_param("yolov8n.ncnn.param")
    App->>Net: load_model("yolov8n.ncnn.bin")
    App->>App: ncnn::Mat::from_pixels_resize 预处理与 letterbox
    App->>Net: create_extractor()
    Net-->>App: Extractor 实例 (ex)
    App->>Ex: ex.input("in0", in_pad)
    App->>Ex: ex.extract("out0", out)
    Ex->>Backend: 按拓扑调度层算子并执行前向计算
    Backend-->>Ex: 输出特征张量 (out)
    Ex-->>App: 解码 stride 8/16/32 proposals 并执行 NMS
```

## 局限与风险：常见误区或局限

- **「ncnn 适合所有 RL 策略」**：大图 MLP/Transformer 策略并非其强项；控制环优先 ORT/TRT。
- **转换算子覆盖**：复杂 ONNX 算子可能需自定义层或简化图。
- **与 MNN 重复选型**：二者功能重叠度高；按 **团队工具链、目标 SoC、已有模型转换经验** 二选一即可。

## 关联页面

- [MNN](./mnn.md)
- [ONNX](./onnx.md)
- [OpenVINO](./openvino.md)
- [TensorRT](./tensorrt.md)
- [RF-DETR](./rf-detr.md)
- [object-detection 选型](../queries/object-detection-model-selection.md)
- [ONNX Runtime vs MNN vs TensorRT](../comparisons/onnxruntime-vs-mnn-vs-tensorrt.md)
- [YOLO26 边缘部署与模型压缩：ONNX、TensorRT、量化、剪枝、蒸馏（YOLO26 Edge Deployment & Compression）](../methods/yolo26-edge-model-optimization.md)：参考边缘部署与模型压缩指南，了解如何通过量化与格式转换将视觉检测模型高效部署至 ncnn 引擎。
- [YOLO26 边缘部署运行时与模型压缩选型](../queries/yolo26-edge-deployment-selection.md)：对照官方 NCNN FP32/FP16 导出边界与机载运行时选型。
- [AI Model Inference and Serving · AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)：对照 AI 模型推理与服务部署流程，评估 ncnn 在 ARM CPU 与 Vulkan GPU 机载节点上的推理延迟与资源占用。

## 参考来源

- [ncnn 官方仓库索引](../../sources/repos/ncnn-official.md)

## 推荐继续阅读

- [Tencent/ncnn](https://github.com/Tencent/ncnn)
- [pnnx](https://github.com/pnnx/pnnx)

---
type: entity
project_id: localmaxxer
project: https://localmaxxer.org/
code: https://github.com/LocalMaxxer/LocalMaxxer
repository_owner: LocalMaxxer
tags: [repo, inference, moe, llm, gpu, software-engineering, serving]
status: complete
updated: 2026-12-28
summary: "LocalMaxxer 是 Rust/Vulkan 推理引擎与本地 Agent 桌面应用，以 GPU 热专家缓存、CPU 并行、SSD 分层、量化及 Turbo 提速；高速 DeepSeek 模式包含低秩专家近似，不等同原模型精确推理。"
original:
  - ../../sources/repos/localmaxxer.md
sources:
  - ../../sources/repos/localmaxxer.md
related:
  - ./qwen4-35b-a3b.md
  - ../methods/ai-model-serving-inference.md
  - ../methods/coding-agent-verification-loops.md
  - ../concepts/llm-inference-vram-estimation.md
---

# LocalMaxxer：小显存 MoE 推理与本地 Agent

## 一句话定义

用 Rust/Vulkan 引擎将大规模 MoE 权重分层放置于 GPU、RAM 与 SSD，配合专家近似和 drafter，为低显存本地聊天、编码和计算机操作提供工具。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MoE | Mixture of Experts | 按 token 路由部分专家 |
| VRAM | Video Random Access Memory | 显卡显存 |
| SSD | Solid State Drive | 分层权重的磁盘存储 |
| MTP | Multi-Token Prediction | 多词元预测辅助生成 |
| KV | Key Value | 注意力历史缓存 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 维护者 | LocalMaxxer contributors |
| 版本与许可 | 0.3.0；MIT，模型和组件需另验 |
| 官方代码 | [固定提交](https://github.com/LocalMaxxer/LocalMaxxer/tree/9e79fe7884d0c8d0e74fcb51e85db691d7022f88) |
| 平台 | Windows/Linux Vulkan 1.3、AVX2；Apple Silicon 路径，DeepSeek 暂无 Mac 支持 |

## 为什么重要

不是让全部权重塞进 8GB 显存，而是减少每个 token 访问慢层的开销。对机器人本地高层 Agent 的部署，更应分别评估模型实际输出质量、显存、RAM、磁盘 IO、尾延迟及工具调用成功率，而非只看 token/s。

## 核心机制与流程

```mermaid
flowchart LR
  U["对话或 Agent 请求"] --> R["MoE 路由与热度"]
  R --> G["GPU 热专家"]
  R --> C["CPU / RAM 专家"]
  R --> S["NVMe 冷专家"]
  R --> T["Fast 模式 standin 近似"]
  G --> O["合并专家输出"]
  C --> O
  S --> O
  T --> O
  O --> D["drafter / 生成判断"]
  D --> A["文本或工具调用"]
```

Qwen4 35B-A3B：23.4GB（2-bit）、32.9GB（4-bit）、42.4GB（5-bit）、49GB（8-bit）。DeepSeek V4.1 Flash UD-IQ1_S 235.9GB；8GB VRAM 并不意味着不再需要系统内存和大容量 NVMe。

实际代码 `deepseek/live.rs` 的 Mode::Fast 会对冷门、低权重专家分流到 `fake`，利用 `standin.rs` 的低秩量化代理计算；部分延迟的真专家可回补。Mode::Exact 移除 standins 与 drafter。runtime.rs 在 Turbo 生成分支还有 logits 修改。因此应把 Turbo 性能和质量单独报告，不能声称经典无损 speculative decoding 保证与原模型逐 token 等价。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant R as runtime.rs
  participant M as DeepSeek Live
  participant G as GPU
  participant T as Tiers RAM SSD
  participant F as Standins
  R->>M: 生成 token
  M->>G: 已缓存专家
  M->>T: 未命中专家查询和读盘
  opt Fast 模式
    M->>F: 低权重专家近似
    F-->>M: 近似贡献
  end
  G-->>M: 专家贡献
  T-->>M: 真专家数据与 CPU 计算
  M-->>R: 合并 logits
```

## 验证与评测

| 作者宣传条件 | Chat / 生成 | Agent / 其他 |
|---|---|---|
| RTX3060 8GB 或 RX6600 8GB，Qwen4 | 100 tok/s | Agent 70、prefill 240 tok/s |
| M4 16GB，Qwen4 | 40 tok/s | 约28 tok/s |
| 8GB GPU，DeepSeek Turbo | 峰值30、通常15–20 tok/s | Turbo off 1–3 tok/s |

严格而言，作者仅列出三种 tested-on 设备，其他硬件表不明确每项是否独立实测，没有可核对的统一 prompt、采样参数、上下文、硬件功耗与质量对照。对照源码与配置完成 3 项静态断言，未编译运行 Rust/Vulkan、模型生成或试玩，无法外推用户 RTX3070 8GB。

## 工程实践

先确认 RAM、NVMe 可用空间、Vulkan 驱动与模型许可；小显存优先用合适量化、短上下文测首 token / decode p99 与任务成功率。比较 Turbo on/off 的同样输入与确定性测试，不将应用 UI 运行等同高质量模型生成。

## 局限与风险

- GPU 是否适配与 GPU 实际速度是两件事。磁盘读放大、PCIe、CPU 带宽、上下文影响结果。
- 模型资源和 chat/工具许可独立于 MIT，桌面 Agent 的文件/终端/浏览器操作应限制范围。所谓离线仅指本地推理；下载、更新及启用的网页工具仍联网。
- 近似专家与 logits 后处理具有质量代价的不确定性；不能将速度数字视为未改变推理分布的准确运行，也不是闭环机器人控制实验。

## 关联页面

- [Qwen4-35B-A3B](./qwen4-35b-a3b.md)
- [AI 模型推理服务](../methods/ai-model-serving-inference.md)
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)
- [LLM 显存估算](../concepts/llm-inference-vram-estimation.md)

## 参考来源

- [官方原文与源码核验](../../sources/repos/localmaxxer.md)
- [官方 README](https://github.com/LocalMaxxer/LocalMaxxer/blob/9e79fe7884d0c8d0e74fcb51e85db691d7022f88/README.md)

## 推荐继续阅读

- [模型服务与推理](../methods/ai-model-serving-inference.md)

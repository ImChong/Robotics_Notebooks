# Atomic Chat｜官方应用、核心与 NVIDIA 基准

- **官方项目：** [Atomic Chat](https://atomic.chat/)
- **应用源码：** [AtomicBot-ai/Atomic-Chat，93e73ce](https://github.com/AtomicBot-ai/Atomic-Chat/tree/93e73ced5e9d2e4c8c33a9ee14688da546019972)
- **核心源码：** [atomic-chat-core，6e5f471](https://github.com/AtomicBot-ai/atomic-chat-core/tree/6e5f471685aab9b3810f93a648bd0a219d1c685d)
- **NVIDIA 基准：** [2026-12-05 七卡原始结果，77c3525](https://github.com/AtomicBot-ai/strata-benchmarks/tree/77c3525a7311035b5637c50b84c16b5dad670a5c/nvidia-7-cards-qwen4-35b-2026-12-05)
- **基准引擎：** [Atomic Engine d4e2ec90f](https://github.com/AtomicBot-ai/atomic-engine/commit/d4e2ec90f)，构建目标 strata-poly，STRATA_GEOMETRY=q4_lite，不是表外的预编译 atomic-v0.1.66-r2。
- **许可：** 应用仓根为 Apache-2.0；引擎、模型、运行环境与第三方组件按各自许可。
- **核对范围：** 应用官方 README、应用与核心职责、核心已加载本地会话的 API 分发与流式响应路径；七卡基准 README、整卡与预算表、RTX 4060 Ti manifest 和引擎日志。不代表全量功能、完整源码或 GPU 实测。
- **通读：** 已完成

4060 Ti 整卡的原始记录在 `4060ti/runs/full-20261205T145705Z/atomic-q4/`。模型文件 SHA-256 为 `662ef4b8404f8c6246d0bc491f6810bfdc85e517ffa1f7da06a454a3cbed93fc`。公开日志区分显存专家缓存与主机内存缓存；剩余专家从文件缓存读取。基准按每个引擎自报 warm decode tok/s，不以生成网页是否正确为评分依据。

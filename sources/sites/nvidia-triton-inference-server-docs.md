# NVIDIA Triton Inference Server｜官方文档核对

- **入口：** [用户指南](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/) · [26.11 发布说明](https://docs.nvidia.com/deeplearning/triton-inference-server/release-notes/rel-26-11.html) · [兼容矩阵](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/introduction/compatibility.html)
- **架构与配置：** [Architecture](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/architecture.html) · [Model Repository](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_repository.html) · [Batchers](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html) · [Metrics](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/metrics.html)
- **核对范围：** 以 r26.11 官方仓库文档快照对照网站架构、仓库布局、动态与序列批处理、模型管理三种模式、请求与排队指标、Jetson 章节及 26.11 版本兼容性。不同后端各自的完整配置不属于本次通读范围。
- **通读：** 已完成

要点：Triton 管协议、版本存放、排队、实例与指标；后端执行模型。动态合批提高利用率但可引入等待；序列调度适合服务端存在状态的模型。同为 ARM 不表示 Jetson 能直接使用 ARM SBSA 服务器镜像。

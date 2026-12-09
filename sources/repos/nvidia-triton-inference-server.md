# Triton Inference Server｜server / core 官方源码

- **server：** [r26.11 快照 1cd10fe364c72bf8c339979c2f06a491880c1906](https://github.com/triton-inference-server/server/tree/1cd10fe364c72bf8c339979c2f06a491880c1906)
- **core：** [r26.11 快照 9e8685dbc82e370af8905c9e2d34295ba1113e5c](https://github.com/triton-inference-server/core/tree/9e8685dbc82e370af8905c9e2d34295ba1113e5c)
- **许可：** 两仓根为 BSD-3-Clause；各后端、模型和容器组件另看各自许可。
- **核对范围：** README、server 的 unary gRPC 前端、core 的 C API、请求入队、模型调度选择、动态调度、资源调度、Payload 与实例执行；没有构建或运行容器、后端及 GPU。
- **通读：** 已完成

源码路径：`src/grpc/infer_handler.cc` 注册回调并调用 `TRITONSERVER_ServerInferAsync`；core 先准备请求，再由 `InferenceServer::InferAsync` 调 `InferenceRequest::Run` 送到模型 scheduler。普通请求通过 rate limiter 分派 `Payload::Execute`，由 `TritonModelInstance::Schedule` 调用后端执行函数；服务端通过异步回调返回结果。不开动态合批时，默认调度器仍用禁用合批的 DynamicBatchScheduler 实现；序列模式另走专门的 scheduler。

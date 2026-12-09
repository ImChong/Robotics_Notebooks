# SParseToBody 项目页与 Live Studio 发布边界

- **论文：** [arXiv v1 归档](../papers/sparsetobody-arxiv-2612-09664.md)
- **官方主页：** [SParseToBody](https://chongyang-99.github.io/SparseToBody/)
- **项目页源码：** [网页前端提交](https://github.com/chongyang-99/SparseToBody/tree/51eb89f65d6b442608c3ff610aad4d13c9b3e15c)，确认包含 Live Studio、回放与部署配置，不是整套研究 Harness。
- **演示后端：** [Hugging Face Space 固定版本](https://huggingface.co/spaces/Arson09/sparsetobody-live-wbc/tree/b53c755f8419bcf0b3e4a0e87cc49690500aeaa0)，公开有 `entrypoint.py`、`live_wbc_server.py` 和 `sparse5_driver.py`；运行依赖作者未公开的 ONNX 策略与部分机器人资产。
- **回放资产：** [独立发布版本](https://huggingface.co/datasets/Arson09/sparsetobody-web-assets/tree/720bfc6fdae2362b1d8f7ae558c73398687cec3b) 是网页回放资源，不是策略检查点或可直接训练的完整数据集。
- **核对范围：** 实际页面按钮与配置、Studio WebSocket / 回放前端、Space 的入口说明与推理/物理子步调用；不将公共前端等同于规划器、论文轨迹编译器和验证重跑。
- **通读：** 已完成

## 发布范围

项目页将 Harness Code 和 ONNX Policies & Assets 标为 Coming soon。普通访客可访问公开的后端源码与回放数据清单，不等于能下载对应的控制器和整套资源。未启动 Space、未调用模拟控制服务、未下载完整回放或权重，仅对源码做静态核查。

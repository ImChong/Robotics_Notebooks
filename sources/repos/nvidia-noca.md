# NVIDIA-Labs Open Computer Agent (NOCA) / NVIDIA 开放电脑操作智能体

> 来源归档（repository / technical white paper）

- **官方仓库：** [NVIDIA/NOCA](https://github.com/NVIDIA/NOCA)，本次固定在 [ccf20b8](https://github.com/NVIDIA/NOCA/tree/ccf20b80fa8633a611d3690a40a612aca763dc09)。
- **原始白皮书：** [NVIDIA-Labs Open Computer Agent: Secure, Scalable Computer Use](https://github.com/NVIDIA/NOCA/blob/ccf20b80fa8633a611d3690a40a612aca763dc09/whitepaper/noca-whitepaper-preview.pdf)，Xuelin Li、Abhishek Pillai、Samir Kumar Nayak 等。
- **发布原文：** [Five Controls That Help Keep Computer-Use Agents Within Scope](https://research.nvidia.com/ai-security/five-controls-help-keep-computer-use-agents-within-scope)，NVIDIA Research，2026-12-18。
- **官方文档：** [总览](https://docs.nvidia.com/noca/docs/overview)、[运行架构](https://docs.nvidia.com/noca/docs/how-it-works)、[原生智能体](https://docs.nvidia.com/noca/docs/how-it-works/agent)。
- **许可：** NVIDIA 自研代码为 Apache-2.0，第三方许可见仓库说明；不包含模型权重。
- **核对范围：** 白皮书 55 页，覆盖摘要、§1–12、附录 A–G（部署、默认值、凭证、操作界面、示例策略、比较口径、评测配置）；发布文章正文和官方文档总览；静态核对固定提交的 [原生调度器](https://github.com/NVIDIA/NOCA/blob/ccf20b80fa8633a611d3690a40a612aca763dc09/agent/src/noca_agent/orchestrator.py) 中计划启用、批次落盘与完成检查。未启动上游沙箱或重跑基准。
- **通读：** 已完成

## Wiki 映射

- [NVIDIA NOCA](../../wiki/entities/nvidia-noca.md)

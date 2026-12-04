# inclusionAI / Realtime-Venus

- **类型：** repo（推理前端示例、异步委派运行时、浏览器 Demo）
- **版本：** [GitHub 固定提交 e53ae8d](https://github.com/inclusionAI/Realtime-Venus/tree/e53ae8d5bde92b30364b26f2e4c13c9db7a8ffea) · [Hugging Face 固定提交 a1d95d3](https://huggingface.co/inclusionAI/Realtime-Venus/tree/a1d95d3ac61416c8db34736b152241396850a6ed)
- **许可证：** 仓库与模型卡标注 Apache-2.0；论文许可单独看 arXiv。
- **论文与详情：** [论文 v3 归档](../papers/realtime_venus_arxiv_2609_13814.md) · [Realtime-Venus](../../wiki/entities/paper-realtime-venus.md)
- **核对范围：** README、两套模型目录与索引、Harness 执行和反馈边界、Demo 会话与测试。固定权重快照为公开未设门槛，核对两种权重索引，未下载权重。
- **通读：** 已完成

## 运行边界

- 独立模型示例位于 `frontend/`；官方模型包提供权重、自定义 Transformers 代码和声码器资源。Browser Demo 的麦克风模式用 Omni，Audio 请走独立入口。
- `demos/server/session.py` 管理 Web 会话；`harness/bridge/host.py` 消费实时输出，在合适边界注入反馈，并根据播放确认更新任务状态。Demo 默认委派通用任务，通用后端通过 Codex App Server；可选角色模型配置并不等于启动了 API。
- 本地仅用 CPU 运行仓库 `tests/`：105 项测试及 70 个子测试通过，覆盖下载选择、部署配置、语音反馈、进度订阅等。未启动真实后端、浏览器串流或 GPU 推理，未复跑论文基准。

# SequenceLink · 官方仓库核对

- **类型：** repo
- **原文：** https://github.com/General-Sequences/sequence-ai
- **项目页：** [General Sequences 官方站点](../sites/general-sequences-sequencelink.md)（https://generalsequences.com/）
- **技术报告：** [Scaling Robot Policies over Wide-Area Networks](../papers/gs-wan-scaling-robot-policies.md)
- **机构：** General Sequences
- **固定版本：** [0.67.2 / f7ea8c3d5e447fef8ddab680037e8e27905a320e](https://github.com/General-Sequences/sequence-ai/tree/f7ea8c3d5e447fef8ddab680037e8e27905a320e)
- **许可证：** Apache-2.0（仓库及 `sequence-ai` 发布包）；`sequence-cloud` 为独立的专有客户端。0.67.2 源码的 `pyproject.toml` 在受支持的 CPython／平台组合下声明 `sequence-cloud~=0.67.2` 依赖；模型、数据和托管服务另行核对。
- **核对日期：** 2026-11-30
- **核对范围：** 固定版本 README、CHANGELOG、PyPI 版本元数据、pyproject、Quickstart、推理/网络组件清单、动作余量调度、链路测量和开源/托管边界文档；核对策略与机器人 Quickstart、`seq/serve_local.py`、`sequence_ai/__init__.py` 和推理服务入口。官网仅用于核对托管产品边界，不代替技术文档和源码。
- **通读：** 已完成

| 官方入口 | 可核验范围 |
|---|---|
| [Quickstart](https://github.com/General-Sequences/sequence-ai/blob/f7ea8c3d5e447fef8ddab680037e8e27905a320e/docs/quickstart.md)与[示例策略](https://github.com/General-Sequences/sequence-ai/blob/f7ea8c3d5e447fef8ddab680037e8e27905a320e/examples/quickstart_policy/policy.py) | 占位策略从图像均值构造 10×7 数组；示例只保留 8 个动作步，不附真机驱动。 |
| [机器人示例](https://github.com/General-Sequences/sequence-ai/blob/f7ea8c3d5e447fef8ddab680037e8e27905a320e/examples/quickstart_robot.py) | 首次等待服务就绪；使用自托管令牌，后台请求下一动作块；根据经过时间跳步；异常或整块过期时调用占位 hold 并从新块恢复；`move_user` 与 `hold_user` 为调用方实现。 |
| [本地 CLI 服务](https://github.com/General-Sequences/sequence-ai/blob/f7ea8c3d5e447fef8ddab680037e8e27905a320e/seq/serve_local.py)与[推理服务](https://github.com/General-Sequences/sequence-ai/blob/f7ea8c3d5e447fef8ddab680037e8e27905a320e/sequence_ai/engine/serve.py) | 从策略目录实例化已注册的类和适配器，用 sample 观测驱动预热及优化核对，CLI 默认生成令牌；支持单请求，也支持已声明的批处理。 |
| [Slack 调度](https://github.com/General-Sequences/sequence-ai/blob/f7ea8c3d5e447fef8ddab680037e8e27905a320e/docs/slack.md)与[链路测量](https://github.com/General-Sequences/sequence-ai/blob/f7ea8c3d5e447fef8ddab680037e8e27905a320e/docs/how-do-i-measure-the-link-between-my-robot-and-my-gpu.md) | 用动作剩余时长、请求外部耗时和实际批耗时判断容量；不加载模型的 bench 测链路，不能代替策略端到端回放。 |
| [开放范围](https://github.com/General-Sequences/sequence-ai/blob/f7ea8c3d5e447fef8ddab680037e8e27905a320e/docs/what-is-open-source-and-what-is-hosted.md) | Apache-2.0 数据面可自托管；区域 GPU 放置、机器生命周期、托管部署与计费属于服务控制面；公开入口的 `transcribe` 转由专有客户端提供。 |
| [v0.67.2 变更记录](https://github.com/General-Sequences/sequence-ai/blob/f7ea8c3d5e447fef8ddab680037e8e27905a320e/CHANGELOG.md)、[PyPI 框架发行包](https://pypi.org/project/sequence-ai/0.67.2/)、[PyPI 平台客户端](https://pypi.org/project/sequence-cloud/0.67.2/) | Git 标签于北京时间 11 月 30 日 03:43:52 创建，PyPI wheel 于 03:36:25 上传；新版主要新增语音转写，CLI 令牌和移除遥操作来自 0.67.1。PyPI 对平台客户端声明 `LicenseRef-Proprietary`。 |

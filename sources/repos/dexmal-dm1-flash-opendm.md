# OpenDM 的 DM1-Flash 发布

- **官方仓库：** https://github.com/dexmal/opendm
- **核对范围：** 2026-12-28 固定 head [68804d3e](https://github.com/dexmal/opendm/tree/68804d3efef1b905d115448aad725c11e43d6dd4)，实际 README、树及 Python 模型/推理目录命名；Apache-2.0 声明。DM1 资产、API 文档存在，opendm/model 与 infer 仍为 DM0.5 实现；未见 DM1 训练 recipe。
- **通读：** 已完成发布文档、模型卡客户端；未能取得服务端源码。
- **映射：** [DM1-Flash](../../wiki/entities/dexmal-dm1-flash.md)。

README 链接 [Dexinf](https://github.com/dexmal/dexinf) 并称 Rust/CUDA 开源，但 GitHub 文件 API 404、git ls-remote 需授权，不能确认公开源码。Docker runtime-0.1.0 发布指南已读，未下载镜像/启动服务。官方示例实测 RTX4090，H100 仅检测。DM0.5 与 DM1 同主仓不同模型，不重复认定其 Python 实现。官方 HF 客户端及实际验证见模型归档。

12 月 29 日补查：HF 新 README 提供 vLLM-Omni OpenPI WebSocket 的实验性部署路径，与既有 Dexinf HTTP 不同。详细接口及固定 revision 对照见[模型归档](../models/dexmal-dm1-flash.md)，并不证明 DM1 训练或 Dexinf 服务端源码公开。

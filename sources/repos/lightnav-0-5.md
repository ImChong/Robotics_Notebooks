# LightNav-0.5 官方代码 / Official Implementation

- **项目：** [Light Origins 发布](../blogs/lightorigins_lightnav_0_5_2026-12-03.md)，2026-12-03 核验。
- **仓库：** [固定 GitHub 提交 c6657e3](https://github.com/lightorigins/LightNav-0.5/tree/c6657e3f6f47657121ff503f93e841134e793ce5)。
- **模型：** [固定模型版本](../models/lightnav-0-5.md)。
- **许可：** [LightNav-0.5 Model License](https://github.com/lightorigins/LightNav-0.5/blob/c6657e3f6f47657121ff503f93e841134e793ce5/LICENSE)，不是前代 Apache-2.0。按许可证正文核对商业使用、再分发与署名。
- **开放范围：** Python 推理和 WebSocket 服务、Habitat / EVT-Bench 入口、MuJoCo 示例。README 指出 INSIGHT-Bench 与 LightWorld-Bench 不可由本仓复现；未确认程序化场景生成器、完整训练数据与配方、端侧 Flash 权重公开。
- **入口：** `lightnav-predict`、`lightnav-serve` 与 `lightnav-ws-client`；`src/lightnav/serving/ws_server.py` 的 `Connection._next` 把解码后的帧交给 `NavAgent.observe`，有指令才调用 `NavService.predict`，由响应构造器回传轨迹与停止字段。未运行模型、模拟器或真机。

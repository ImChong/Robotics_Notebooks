# LightNav-0.5 官方代码 / Official Implementation

- **项目：** [Light Origins 发布](../blogs/lightorigins_lightnav_0_5_2026-12-03.md)，2026-12-03 核验。
- **仓库：** [固定 GitHub 提交 c6657e3](https://github.com/lightorigins/LightNav-0.5/tree/c6657e3f6f47657121ff503f93e841134e793ce5)。
- **模型：** [固定模型版本](../models/lightnav-0-5.md)。
- **许可：** [LightNav-0.5 Model License](https://github.com/lightorigins/LightNav-0.5/blob/c6657e3f6f47657121ff503f93e841134e793ce5/LICENSE)，不是前代 Apache-2.0。按许可证正文核对商业使用、再分发与署名。
- **开放范围：** Python 推理和 WebSocket 服务、Habitat / EVT-Bench 入口、MuJoCo 示例。README 指出 INSIGHT-Bench 与 LightWorld-Bench 不可由本仓复现；未确认程序化场景生成器、完整训练数据与配方、端侧 Flash 权重公开。
- **入口：** `lightnav-predict`、`lightnav-serve` 与 `lightnav-ws-client`；`src/lightnav/serving/ws_server.py` 的 `Connection._next` 把解码后的帧交给 `NavAgent.observe`，有指令才调用 `NavService.predict`，由响应构造器回传轨迹与停止字段。未运行模型、模拟器或真机。


## 2026-12-24 复核

- 新固定版本：[676d5f2](https://github.com/lightorigins/LightNav-0.5/tree/676d5f2b889ea1c10aa6ac59487c09b6e2be83cc)；[ConfluxNav](https://luoac.github.io/ConfluxNav-web/) 项目页确认为后训练报告并链接此仓库。
- 通读 README、LICENSE、核心 `agent.py`、`traj_vocab.py`、`serving/ws_server.py`；补查部署、相机、协议、配置和公开评估文档。Python 推理返回 10×3 [前向米、向左米、逆时针弧度] 累计本体坐标航点；三层码字相加、除 Jacobian 权重、根据表示和速度先验换算后进行 SE(2) 积分。原先论文策略无本体条件与发布服务每回合本体配置是不同接口证据。
- [EVT-Bench 文档](https://github.com/lightorigins/LightNav-0.5/blob/676d5f2b889ea1c10aa6ac59487c09b6e2be83cc/docs/EVAL_EVT_BENCH.md)：HFOV、机器人可视网格和分片数影响指标；默认 30 shards，1,405 episodes/variant。官方客户端非零 rc 时可能重复上次动作，不应当成真机安全机制。
- [IndoorUAV 文档](https://github.com/lightorigins/LightNav-0.5/blob/676d5f2b889ea1c10aa6ac59487c09b6e2be83cc/docs/EVAL_INDOORUAV.md)：固定高度、无物理/碰撞的位姿跳转协议，依终止条件区分 official（仅完成指令）和 all（全路线）均值。并非 3D 飞控验证。当前固定公开权重全路线 unseen 29.6%、seen 31.7%；内部权重及不同速度条件不可混比。
- 根 [Light License](https://github.com/lightorigins/LightNav-0.5/blob/676d5f2b889ea1c10aa6ac59487c09b6e2be83cc/LICENSE) 覆盖其许可下发布的权重、配置、代码及文档；超过任一商业阈值之前须书面商业许可，附属方累计、云端计终端设备；内部非商业研究例外要求第三方无法访问。超过 10k 月活或月收入 USD1M 产品有署名条件。第三方组件仍遵各自许可（如 EVT-Bench CC BY-NC-SA 4.0、MuJoCo demo 子目录 Apache-2.0）。

# Snappy & Harambot：可打印舵机机器人与 Robot Studio

- **原文：** [https://github.com/visnia-ai/snappy-and-harambot](https://github.com/visnia-ai/snappy-and-harambot)
- **固定版本：** `34e9897e89846a5eb0cc9f2edf30af8aee227c8a`（2026-12-28 核查）
- **核对范围：** 根 README、studio README 的功能/注册/运行/数据流、两款 BOM、Snappy spec 与设计记录、robot.toml、Studio __main__/registry/server/live/policy、robogym adapter 核心调用以及 pyproject 依赖；未逐文件审计全部 CAD 和硬件固件。
- **通读：** 已完成
- **验证：** 直接运行 studio.robot.discover_robots，确认 Snappy 和 Harambot 注册适配器两项；读取 12 个 policy.onnx 路径，未运行训练、CAD 构建、实际机器人或远程 GPU。MIT 自有代码，第三方资产另有条款。

## 核心一手资料

- [总 README](https://github.com/visnia-ai/snappy-and-harambot/blob/34e9897e89846a5eb0cc9f2edf30af8aee227c8a/README.md)
- [Studio 文档](https://github.com/visnia-ai/snappy-and-harambot/blob/34e9897e89846a5eb0cc9f2edf30af8aee227c8a/studio/README.md)
- [Snappy BOM](https://github.com/visnia-ai/snappy-and-harambot/blob/34e9897e89846a5eb0cc9f2edf30af8aee227c8a/robots/crab-hd1910-hang/BOM.md)
- [Harambot BOM](https://github.com/visnia-ai/snappy-and-harambot/blob/34e9897e89846a5eb0cc9f2edf30af8aee227c8a/robots/harambot-v1.1/BOM.md)
- [入口](https://github.com/visnia-ai/snappy-and-harambot/blob/34e9897e89846a5eb0cc9f2edf30af8aee227c8a/studio/studio/__main__.py)
- [注册](https://github.com/visnia-ai/snappy-and-harambot/blob/34e9897e89846a5eb0cc9f2edf30af8aee227c8a/studio/studio/registry.py)
- [实时服务](https://github.com/visnia-ai/snappy-and-harambot/blob/34e9897e89846a5eb0cc9f2edf30af8aee227c8a/studio/studio/server.py)
- [策略](https://github.com/visnia-ai/snappy-and-harambot/blob/34e9897e89846a5eb0cc9f2edf30af8aee227c8a/studio/studio/policy.py)
- [仿真适配器](https://github.com/visnia-ai/snappy-and-harambot/blob/34e9897e89846a5eb0cc9f2edf30af8aee227c8a/gym/robogym/studio_adapter.py)

## 知识映射

- [Snappy & Harambot：可打印舵机机器人与 Robot Studio](../../wiki/entities/snappy-and-harambot.md)

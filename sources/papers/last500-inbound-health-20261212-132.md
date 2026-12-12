# OpenAI Gym Retro：原文核对

- **类型：** papers
- **固定原文：** <https://arxiv.org/pdf/1804.03720v1>
- **核对范围：** Nichol 等配套 Sonic benchmark 第 1–5 节及附录 A–B，另对应官方 Gym Retro 项目公告。
- **通读：** 已完成

§3.9 明确各测试关卡分别运行与适配，禁止测试关卡间传递信息；Table 1 的 Joint PPO 3127.9±116.9 对应此协议。

使用旧 Gym Retro 集成时，应把训练初始化、测试期交互预算与每关重置分开记录。

该表不是纯零样本，也不是通用游戏代理或真实机器人结果；环境 ROM 另受权利与分发限制。

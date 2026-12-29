# OpenLAM 官方源码

- **链接：** https://github.com/primotion-ai/OpenLAM/tree/dca8bb8b554ea890f61522b90da411970e1a4fcb
- **许可：** docs/THIRD_PARTY.md 明确未指定项目级和模型权重许可；上游 Wan/openpi/OpenWAM/Gemma 按独立条款，不应自动认定可商用。
- **核对范围：** 根 README、pyproject、权重及实际执行指南、第三方声明、核心 inference/v5/试验评分入口。固定树仅获取文字及源码，未克隆巨大演示资产。
- **通读：** 已完成

开源代码包含预训练、离线标签、LARY、Wan训练与OpenWAM/π0.5/灵巧手适配；Python3.11–3.12、PyTorch≥2.7，不同策略需隔离环境。encode_views输入[B,V,2,3,224,224]输出[B,V,7,1024]均值；推理策略仅需当前多视图/状态/指令。实际机器人参考生成不是完整硬件闭环，host负责限位、IK、碰撞检查、watchdog和急停。YAM/Piper 50×14，Wuji32×58；YAM 40 targets 30Hz，Piper可变ticks同步，小心状态时间戳；Wuji16步后重规划。未开电机或远程服务。

官方HF index与评分器核对，原始 trials.summarize 三个合成断言（1/2成功、拒绝重复episode和非布尔标记）通过；未执行模型、训练、仿真或真机。

[知识页](../../wiki/entities/paper-openlam.md)

# Embo-Harness: Towards Understanding Frontier-Model-as-Policy Harness｜源码归档

- **仓库：** <https://github.com/DravenALG/Embo-Harness>
- **固定版本：** [d430c9e](https://github.com/DravenALG/Embo-Harness/tree/d430c9e13fd2425b30535b6ebe0c129b4da83c4b)
- **论文：** [原文归档](../papers/embo-harness.md)
- **项目页：** [官方项目](../sites/embo-harness.md)
- **许可：** [S-Lab License 1.0](https://github.com/DravenALG/Embo-Harness/blob/d430c9e13fd2425b30535b6ebe0c129b4da83c4b/LICENSE)，非商业；商业使用或重分发请联系贡献者。两个子模块单独适用各自许可。
- **核对日期：** 2026-12-10
- **核对范围：** README、LICENSE、YAML 默认配置、服务启动、同步观测/动作请求校验、Codex 动作与 VLA 参考分支、executor 插值。未执行端到端评测；未审计整个代码库或第三方资产。
- **通读：** 未完成

## 运行入口

- `scripts/serve_harness.py` 注入模型客户端、可选 VLAService 与 HarnessPolicy，然后启动 WebsocketPolicyServer。`infer` 把请求传给 policy，并返回动作数组；默认一连接、一仿真环境。
- `src/evaluation/robolab_bench/harness_policy.py` 校验回合步序，再调用客户端 `act`；同步目标由 `src/agent/executor.py` 插值。VLA 参考模式由 `src/agent/client.py` 把拟议关节动作中的终点转成当前动作表示，关联同一控制步，再接收 `refine_act`。
- README 的单任务仿真入口在 RoboLab 子模块（`da6c2592bae71f220ac54526db33a4171fdad67f`），openpi 子模块为 `aa6420561529593114160d05e5ad155792b272f3`；需要 LFS 仿真资产、Isaac Lab 与模型访问。仓库默认模型与 VLA 开关不同于论文最终配方。

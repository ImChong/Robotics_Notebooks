# WondayAI RoboSandbox_API 官方仓库

- **类型：** repo
- **仓库：** https://github.com/WondayAI/RoboSandbox_API
- **发布提交：** [初次公开发布，5eb5120](https://github.com/WondayAI/RoboSandbox_API/commit/5eb51207e4970508506ae517c00686d456c1e888)，UTC 2026-12-15 21:04，北京时间 2026-12-16 05:04。
- **许可证：** Apache-2.0（SDK 仓库；上游运行时、镜像和资产各自另计）。
- **核对范围：** 固定版本的 README、使用环境与 Provider 文档、适配器说明、接口协议、WonderSim 部署文档、脚本和动作记录。核对生命周期、两个适配器的并行与动作区别，以及回放与闭环策略的分界。
- **通读：** 已完成

## 一手材料

- [README](https://github.com/WondayAI/RoboSandbox_API/blob/5eb51207e4970508506ae517c00686d456c1e888/README.md) · [环境与动作/观测说明](https://github.com/WondayAI/RoboSandbox_API/blob/5eb51207e4970508506ae517c00686d456c1e888/docs/environments.md) · [适配器指南](https://github.com/WondayAI/RoboSandbox_API/blob/5eb51207e4970508506ae517c00686d456c1e888/adapters/README.md)
- [Python 协议](https://github.com/WondayAI/RoboSandbox_API/blob/5eb51207e4970508506ae517c00686d456c1e888/src/robosandbox_api/base_env/protocol.py) · [Provider 指南](https://github.com/WondayAI/RoboSandbox_API/blob/5eb51207e4970508506ae517c00686d456c1e888/docs/provider-guide.md)
- [WonderSim 部署](https://github.com/WondayAI/RoboSandbox_API/blob/5eb51207e4970508506ae517c00686d456c1e888/docs/wondersim.md) · [回放入口](https://github.com/WondayAI/RoboSandbox_API/blob/5eb51207e4970508506ae517c00686d456c1e888/demos/consumer/wondersim.py) · [267 条动作的原始 JSON](https://github.com/WondayAI/RoboSandbox_API/blob/5eb51207e4970508506ae517c00686d456c1e888/demos/consumer/expert_replay/assets/sample_211_pi_x5_ee_trace.json)

## 对 wiki 的映射

- [RoboSandbox_API 详情](../../wiki/entities/project-robosandbox-api.md)

## 本次本地验证

固定提交的 CPU 滑块 `first_episode.py` 实跑：移动策略三步到 3 cm、得 1.0；`--hold` 五步不动、得 0.0。仅验证本地 Source 会话与评分，不代表三个仿真后端已经实跑。

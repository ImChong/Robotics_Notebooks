# RoboJEPA（多本体动作条件潜世界模型的规模律） 官方代码

- **类型：** GitHub 仓库
- **仓库：** <https://github.com/facebookresearch/robo_jepa>
- **核查 commit：** `f93106f5f4a451fd526d51778aa8ab7c852eb824`
- **许可证：** CC BY-NC-SA 4.0 源码及模型，数据和编码器许可需分别核对
- **论文：** <https://arxiv.org/abs/2610.10515>
- **项目页：** <https://robojepa.github.io/>
- **核查日期：** 2026-12-25
- **核对范围：** 官方 README、目录树与上述关键入口源码的调用关系，不运行外部脚本。
- **通读：** 已完成

## 复现入口与边界

公开 app.main、app.main_distributed 训练以及 app.robo_jepa.world_model.WorldModel.load_pretrained。scripts/deployment/agents/world_model/policy_client.py 接机器人 server，mpc_utils.cem 采样7D（平移3/旋转3/夹爪1），translation_only/use_gripper 控制实际搜索维度；WorldModel.rollout/step 使用缓存，跨 rank 汇总候选并选精英。README 列 22M–8B 多步 checkpoint 与 720p 三视图微调权重直链，需单独 frozen encoder 权重。未下载大权重或启动真机。

## 关联资料

- [论文](../papers/robojepa_arxiv_2610_10515.md)
- [项目页](../sites/robojepa.md)
- [知识节点](../../wiki/entities/paper-robojepa.md)

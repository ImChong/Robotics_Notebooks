# V-JEPA Policy（预测视觉潜变量世界动作模型） 官方代码

- **类型：** GitHub 仓库
- **仓库：** <https://github.com/breez3young/VJEPA-Policy>
- **核查 commit：** `d0e75c44463f85942f3580813fbcfe904cc0cf15`
- **许可证：** MIT 源码；任务 checkpoint 尚未公开
- **论文：** <https://arxiv.org/abs/2609.37250>
- **项目页：** <https://breez3young.github.io/vjepa-policy/>
- **核查日期：** 2026-12-25
- **核对范围：** 官方 README、目录树与上述关键入口源码的调用关系，不运行外部脚本。
- **通读：** 已完成

## 复现入口与边界

release 分支含 scripts/train_vjepa_policy_fresh_packed48.sh、train_vjepa_policy_droid_init.sh 和 predictor-only pretrain；VJEPAPolicy.forward 先 no_grad 编码 target/context，再 predictor 取 K/V、action_expert 返回预测/目标速度，mask padding、合成两损失。LIBERO evaluate_policy.sh 启动 serve_policy.py 的 VJEPAPolicyServing 与 WebsocketPolicyServer，client 读取仿真观测、请求 action chunk 并执行。没有公开作者任务 checkpoint，需自行训练后使用。

## 关联资料

- [论文](../papers/vjepa_policy_arxiv_2609_37250.md)
- [项目页](../sites/vjepa-policy.md)
- [知识节点](../../wiki/entities/paper-vjepa-policy.md)

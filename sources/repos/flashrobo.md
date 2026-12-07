# FlashRobo｜官方实现

- **链接：** <https://github.com/xiyuanyang45/FlashRobo>
- **固定版本：** [a49d1bcf43bcba869a949ce69043b6bf63616cfa](https://github.com/xiyuanyang45/FlashRobo/tree/a49d1bcf43bcba869a949ce69043b6bf63616cfa)
- **许可证：** Apache-2.0；派生组件、基础模型和模拟器依各自条款。
- **论文及项目页：** [报告](../papers/flashrobo-technical-report.md) · [项目](../sites/flashrobo.md)
- **核对范围：** 根 README、后训练奖励 CPU 测试、评测 README 与 `eval_libero.sh` / `_common.sh` / `serve_model.sh`、TP2 入口与两个 PEAR 固定版本的脚本。
- **通读：** 已完成

- `1_post_training/` 将奖励及提示补丁应用到 PEAR `f32aa1f`；六项 CPU 测试通过，覆盖成功门控、成本下限和不稳定惩罚。
- `2_multi_token_prediction/` 提供 rollout 采集、训练和接受率评测布局；没有运行草稿模型。
- `evaluation/scripts/_common.sh` 委托 PEAR 自带评测脚本，后者启动 vLLM rollout；独立的 `serve_model.sh` 不是默认评测依赖。
- `3_deployment/megakernel_tp2/` 基于 PEAR `b8dbee6` 应用 TP2 补丁。加速复现要求双 B300 与 NVLink，区别于 BF16 成功率环境。本次仅检查关键 shell 入口语法，未做 GPU 或实际部署测试。

- [FlashRobo 详情](../../wiki/entities/paper-flashrobo.md)

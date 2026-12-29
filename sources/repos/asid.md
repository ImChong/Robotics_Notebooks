# ASID：主动探索辨识仿真参数 源码发布

- **代码：** https://github.com/WEIRDLabUW/asid
- **固定版本：** [cf2cb670fb983f67cf2af156d4e17b4a690787e2](https://github.com/WEIRDLabUW/asid/tree/cf2cb670fb983f67cf2af156d4e17b4a690787e2)
- **论文：** https://arxiv.org/abs/2404.12308v2
- **项目：** https://weirdlabuw.github.io/asid/
- **核对范围：** README、实际训练/控制入口及核心调用；未运行GPU仿真或真机。
- **通读：** 已完成
- **核对日期：** 2026-12-29

## 运行入口

train.py 的 Hydra run_experiment → make_vec_env → SAC.learn，ASIDRewardWrapper.estimate_loss_grad 从同一 full_state 分别扰动 +delta/-delta 参数并 step，get_reward 计算 trace(grad.T @ grad) 后裁剪；LoggerCallback 评估及保存策略。实测此代码路径仅文档/源代码核查，不运行训练。

## 发布边界

公开仓库只是 Fisher objective 和杆摩擦/惯量探索训练；未见完整真机辨识和下游执行入口或权重。无顶层 LICENSE（仅 Franka 资产许可证），商用前核对。相机标定与物体状态估计、参数范围和安全探索均为前提。

- [论文](../papers/asid.md) · [详情](../../wiki/entities/paper-asid.md)

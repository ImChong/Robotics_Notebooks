# JAM: A Joint-Embedding Predictive Action Model for Visual Robot Control：源码

- **类型：** repo
- **论文：** [arXiv:2612.10944v1](https://arxiv.org/abs/2612.10944v1)
- **项目页：** https://mengmouxu.github.io/Jam/
- **代码：** https://github.com/Mengmouxu/JAM
- **固定提交：** [ac0b960aee6094338eafd2398bc810e922ea742d](https://github.com/Mengmouxu/JAM/tree/ac0b960aee6094338eafd2398bc810e922ea742d)

## 核对的入口与发布边界

- MIT 实现；官网和仓库公开 [LIBERO Small EMA](https://huggingface.co/Mengmouxu/JAM-LIBERO-Small) 与 [RoboTwin Base EMA](https://huggingface.co/Mengmouxu/JAM-RoboTwin-Base)；骨干与数据适用各自条款。
- LIBERO：examples/rollout.sh → eval.libero.eval_manager → eval.libero.roboscope → RoboScope PolicyProcessAdapter / 环境执行器。JAMPolicyService 复用 close_loop 的加载与 OSC 限幅辅助函数；Session.act 每次更新历史，在重规划边界调用 predict_native_actions，按图像采集间隔返回子块给环境执行器。
- RoboTwin：eval.robotwin.qualify 先保存可行种子与语言任务，case_eval 再读取案例及权重做闭环评估。不能交换两种适配器、检查点或动作单位。
- 训练根入口 train.py；DINOv3 骨干访问需单独申请。静态核对未下载完整权重或跑仿真。

[论文归档](../papers/jam.md) · [项目页归档](../sites/jam.md) · [独立详情](../../wiki/entities/paper-jam.md)

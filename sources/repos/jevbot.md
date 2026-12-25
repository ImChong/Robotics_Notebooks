# JevBot 官方代码

- **仓库：** <https://github.com/AIGeeksGroup/JevBot>
- **固定提交：** <https://github.com/AIGeeksGroup/JevBot/tree/ace808349ffd2b2c6130138981bb24584e250746>
- **论文：** <https://arxiv.org/abs/2612.38446>
- **项目页：** <https://aigeeksgroup.github.io/JevBot/>
- **模型：** <https://huggingface.co/AIGeeksGroup/JevBot>。
- **许可：** 固定提交的37文件清单未见 LICENSE；不假设可任意重用。
- **核对范围：** README、完整文件清单，jobs/common.sh、kf_collect/kf_train/kf_grpo/kf_eval作业入口、scripts/setup.sh、rlbench_rl/kf_common.py、kf_heads.py、kf_collect.py、kf_train.py、kf_grpo.py、kf_eval.py、gpu_pool.py、sim_worker.py、robot_use/loop.py 核心调用及配置；未下载模型或运行 GPU；CPU 内存执行原始 kf_common.py，200×144 下 offsets 0/200/400/600/744/888/1032/1034/1036、bin center encode→decode 往返测试通过。
- **通读：** 已完成

## 运行路径与边界

- setup.sh 将 Matilda-Decision-v1 固定到 be4954283ee026a279b01ffe21b7579b10d4465d。jobs/common.sh 设置 JEVBOT_KF_BINS=200x144；裸模块默认100x72，不可直接沿用。工作区绝对目标以 bin center 解码至米和 xyzw 四元数。
- kf_collect.py 对 reset_kf 返回示范做 step_kf 回放，仅成功 episode 保存 rows.jsonl 与图像；kf_train.py 合并先前 adapter 后训练当前 LoRA/head，交叉熵按八段。
- kf_grpo.sbatch 采用20更新和 top5、T=1、2×4 minibatches、0.2/0.28 clip（源码文件顶部还描述 PEAR-style 消融，运行参数决定实际算法）。两段各20更新。
- kf_eval.py 校验训练 bins，GpuPool.apply_policy 递归解析 init_policy 路径并合并适配器，kf_pred 用最后 hidden state、FP32 head 和逐段 argmax，step_kf 推进 RLBench，输出逐 episode 和摘要 JSON。默认25次/任务，seed offsets 0/100/200/300。源码返回 env 成功等信息，但 kf.request 只取可见状态图像。
- robot_use/loop.py 是增量单选接口，不等同最终关键帧路径。仓库中未见 RM75 实机 SDK、6240 条 MuJoCo twin 适配数据及对应 checkpoint 的独立可运行入口，不能宣称复现真机。
- README 的论文占位地址 xxx 用正式 arXiv ID 替代；原作者 repo 自身未修改。

## 对 wiki 的映射

- [JevBot](../../wiki/entities/paper-jevbot.md)

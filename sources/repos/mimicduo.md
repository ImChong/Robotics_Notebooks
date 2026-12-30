# MimicDuo 三平台训练与评估实现

- **原文：** [CUDA](https://github.com/mimicduo/MimicDuo/tree/9eadd5ae87c51e2543fe7a24aab0e457ec2076d5)
- **其他后端：** [ROCm](https://github.com/mimicduo/MimicDuo-ROCm/tree/576046c6b83523904b48ac13616654f19ef845d5) · [Metal](https://github.com/mimicduo/MimicDuo-Metal/tree/735d2ac52912683c82203819a7b6203d136da276)
- **论文：** https://arxiv.org/abs/2612.45358
- **项目页：** https://mimicduo.github.io/
- **许可：** MITNC-1.0（MIT + NO CLAUDE，排除指定主体与用途，并有下游限制，不等同标准 MIT）；BONES-SEED 需申请访问，第三方许可独立核查。
- **核对范围：** 固定三仓库树、README、CUDA LICENSE、四份技术指南、train/eval launcher、CLI、runner、引擎适配层、curriculum 与数据/网络关键接口。12 个下载的 Python 文件 AST 检查与两个 launcher bash -n 通过；仅核验源码接口，不运行训练、GPU 内核、完整数据或真机。其他后端依据官方 README 和目录，未复跑。
- **通读：** 未完成
- **映射：** [MimicDuo](../../wiki/entities/paper-mimicduo.md) · [论文归档](../papers/mimicduo-2612-45358.md) · [项目页归档](../sites/mimicduo-project.md)

## 入口与开放边界

CUDA: `configs/train.sh` 要 MMAP_DIR 或 BONES_PT，并默认必需 PRIOR_TABLES；显式 ALLOW_NO_PRIORS=1 是消融。进入 `mimicduo/train/cli.py`（MimicDuoTrainer），warmup_and_capture 后 step_iter 重放 CUDA graph，按迭代调用 BonesFastExam.run_exam、failure_curr.observe_exam；oracle pool 的 inject_branch_starts_inplace 与 restore_branch_obs_hist_inplace 在 rollout_and_bwd 开始时恢复状态，返回解析梯度及价值更新，save_checkpoint 写出 EMA 权重。引擎 sim.py 仅导入 motrixgrad.g1.sim.G1CudaSim；底层专用 MotrixGrad 预编译 wheel 而非通用拓扑 CUDA 源码。eval.sh 调用 eval_bones_unified 等独立评估脚本。仓库没有已确认的 G1 真机 SDK 部署入口。

官方 AMD W7900 4k 更新指标与论文 5090 同更新数比较，不同硬件/功率；Metal M5 Max 单 seed 4k 476.4s、3.83 GiB（其内存口径同 CUDA 不等价），scON 在3950更新零失败、4000更新2个失败，scOFF 4000 零失败。公开 LAFAN1 与设备验证须区分；不可把引擎 microbenchmark 当成端到端训练。

2026-12-30 GitHub Releases API v0.1.0 实测：CUDA prior 表约1.09 MB、seed1 35k/4k 两份约70.97 MB checkpoint；ROCm 3950 seed0 约70.97 MB；Metal 4k seed0 导出包约65.68 MB。均有 SHA256SUMS，未下载二进制/检查点，未核对其内部参数。

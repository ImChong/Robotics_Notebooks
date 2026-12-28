# H1 Humanoid Locomotion with Massively Parallel RL

- **原文 / 仓库：** [AndrewHrechyn/h1-humanoid-rl 固定提交](https://github.com/AndrewHrechyn/h1-humanoid-rl/tree/77f5ee04610f70dab61f1c94aea465888a71374d)，MIT，配置和机器人模型另有 BSD-3-Clause。作者为 Andrew Hrechyn，非论文。
- **模型卡：** [Hre4ka/h1-humanoid-rl 固定版本 d30eb82a4952d05d6949770aa65ee963683c6333](https://huggingface.co/Hre4ka/h1-humanoid-rl/tree/d30eb82a4952d05d6949770aa65ee963683c6333)，MIT、非 gated；API 文件列表42项、约15.97 MB，含9个 ONNX，模型卡列出9组 final checkpoint/config。后续2k、背包、地形、楼梯权重未公开。
- **核对范围：** 完整 README（404行）、LICENSE、训练与配置（`train.py`、`sweep.py`、`common.py`、`h1_tasks/` 的 delay、DR、背包及地形/楼梯任务）、`configs/rsl_rl_ppo_cfg.py`、已提交 agent/env 参数、`eval_robustness.py`、`eval_mujoco.py`、`play_mujoco.py`、结果表与 `robustness_delay.json`、Hugging Face 模型卡及固定 revision 文件列表。源码核对仅针对项目自身可见代码，未核读全部 Isaac Lab、RSL-RL 上游实现；两篇乌克兰语教学笔记仅定位相关 PPO/并行章节。
- **通读：** 已完成

## 一手证据与复核

- [README](https://github.com/AndrewHrechyn/h1-humanoid-rl/blob/77f5ee04610f70dab61f1c94aea465888a71374d/README.md)
- [训练配置](https://github.com/AndrewHrechyn/h1-humanoid-rl/blob/77f5ee04610f70dab61f1c94aea465888a71374d/configs/rsl_rl_ppo_cfg.py)、[随机延迟 action](https://github.com/AndrewHrechyn/h1-humanoid-rl/blob/77f5ee04610f70dab61f1c94aea465888a71374d/h1_tasks/delayed_actions.py)、[DR 配置](https://github.com/AndrewHrechyn/h1-humanoid-rl/blob/77f5ee04610f70dab61f1c94aea465888a71374d/h1_tasks/flat_dr_env_cfg.py)
- [训练汇总](https://github.com/AndrewHrechyn/h1-humanoid-rl/blob/77f5ee04610f70dab61f1c94aea465888a71374d/results/summary.md)、[DR 原始数据](https://github.com/AndrewHrechyn/h1-humanoid-rl/blob/77f5ee04610f70dab61f1c94aea465888a71374d/results/robustness_delay.json)、[MuJoCo 结果](https://github.com/AndrewHrechyn/h1-humanoid-rl/blob/77f5ee04610f70dab61f1c94aea465888a71374d/results/mujoco.md)
- [MuJoCo PD、观察与 delay 实现](https://github.com/AndrewHrechyn/h1-humanoid-rl/blob/77f5ee04610f70dab61f1c94aea465888a71374d/play_mujoco.py)、[60 episode 统计入口](https://github.com/AndrewHrechyn/h1-humanoid-rl/blob/77f5ee04610f70dab61f1c94aea465888a71374d/eval_mujoco.py)

在 CPU 上，对 26 Python 文件运行 AST 解析（全部通过），读取提交的 JSON 重算 512 robots × 3 seeds 的倒地数：40 ms DR+delay 0、0、1（0.0651±0.1128%）；60 ms 0、3、8（0.7161±0.7893%）；增益×0.7 10、38、64（7.2917±5.2746%）；基线和 DR 的60 ms 都为1536/1536。各组迭代采样量 n×24×500；纯 MuJoCo 原始 per-seed 表转回20条每 seed 的计数：40 ms baseline 19+5+17=41/60、DR 11+12+20=43/60、DR+delay=0/60；60 ms 两个对照均60/60，DR+delay=0/60（作者报告）。这些是数据、时序和源码一致性核查，不是训练/物理闭环复现。没有将真实机器人接入。

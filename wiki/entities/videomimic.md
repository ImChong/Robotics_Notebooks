---

type: entity
tags: [repo, motion-retargeting, humanoid, video-imitation, reinforcement-learning, nvidia]
status: complete
updated: 2026-12-07
summary: "VideoMimic 将单目人体视频转为可仿真跟踪的人形参考运动并训练 RL 策略；与 CRISP、OmniRetarget 常在论文/项目页作基线对比。"
related:
  - ../concepts/motion-retargeting.md
  - ../methods/crisp-real2sim.md
  - ./paper-hrl-stack-03-omniretarget.md
  - ../tasks/humanoid-locomotion.md
  - ./paper-zest.md
sources:
  - ../../sources/repos/videomimic.md
  - ../../sources/papers/omniretarget_arxiv_2509_26633.md
---

# VideoMimic

**VideoMimic**（<https://github.com/hongsukchoi/VideoMimic>，<https://videomimic.github.io/>）实现 **视频驱动的人形运动模仿**：从单目人体视频估计运动，生成仿真中可跟踪的参考轨迹，并训练物理策略使人形复现技能。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 用参考奖励训练跟踪策略 |
| HMR | Human Mesh Recovery | 视频侧人体姿态估计 |
| Retargeting | Motion Retargeting | 人体参考映射到机器人骨架 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |

## 为什么重要

- **端到端视频→机器人**：把重定向、地形/接触建模与模仿学习放在同一研究叙事里，代表「不先手工 MoCap」的一条路线。
- **对比基准**：[OmniRetarget](./paper-hrl-stack-03-omniretarget.md) 论文将 VideoMimic 列为基线（软惩罚、偏地形交互，缺 interaction-preserving 硬约束与数据增广）。[ZEST](./paper-zest.md) 把 VideoMimic 读成偏 locomotion 的 real-to-sim-to-real，而自己强调间歇全身接触的舞/爬箱技能。[PRISM Real2Sim2Real loco-manip](./paper-prism-real2sim2real.md)（arXiv:2609.38172）同样走 **人视频→Real2Sim→RL**，但用 **V2V counterfactual** 扩 **pick–carry–drop** 数据，并强调 **深度+摇杆** 无 reference 部署。

## 流程概念

```mermaid
flowchart LR
  video["单目视频"] --> est["人体运动估计"]
  est --> ret["重定向 + 场景/接触建模"]
  ret --> sim["仿真 RL 跟踪"]
  sim --> real["真机部署（论文设定）"]
```

## 源码运行时序图

入口：Real2Sim `bash real2sim/process_video.sh <video> <start> <end> <stride> g1 <height>`；仿真训练 `torchrun --nproc-per-node 2 legged_gym/scripts/train.py --task=g1_deepmimic_proj_heightfield`（分阶段脚本 `train_stage_1..4*.sh`）；仿真回放与导出 `bash simulation/videomimic_gym/legged_gym/scripts/play_terrain_policy.sh`；真机部署 `./videomimic_inference_real eth0`（或 `sim2real/scripts/start_robot.sh`）。

```mermaid
sequenceDiagram
  autonumber
  participant R2S as process_video.sh + preprocess_human.sh
  participant Recon as stage1..3 megasam / megahunter / postprocess
  participant Ret as stage4 robot_motion_retargeting.py
  participant Tr as legged_gym train.py + OnPolicyRunner
  participant Env as G1DeepMimic + ReplayDataLoader
  participant Pl as play.py PlayManager
  participant Real as videomimic_inference_real.cpp

  R2S->>R2S: 依次运行 SAM2、ViTPose、VIMO、BSTRO 提取掩码、姿态与触地
  R2S->>Recon: megasam_reconstruction.py 重建点云，megahunter_optimization.py 对齐人与场景
  Recon->>Ret: postprocessing_pipeline.py 重力标定并 NKSR 网格化，输出 background_mesh.obj
  Ret-->>Tr: PyRoKi 求解全身重定向并写出 retarget_poses_g1.h5
  Tr->>Env: task_registry.make_env 创建 G1DeepMimic 与 DeepMimicTerrain，载入参考轨迹
  loop 4 阶段训练（MCPT / Terrain RL / DAgger 蒸馏 / RL 微调）
    Tr->>Env: OnPolicyRunner.learn() 调 alg.act() 采样并步进 IsaacGym
    Env-->>Tr: 返回 obs/rewards/dones，alg.update() 更新 ActorCritic
  end
  Pl->>Env: PlayManager 载入 checkpoint 回放并启动 Viser UI
  Pl-->>Real: export_policy_as_jit() 导出 TorchScript 策略字典 .pt
  Real->>Real: 订阅 Unitree DDS rt/lowstate 与 ROS 高程点云，50 Hz 调 active_module.forward() 下发 rt/lowcmd
```

图依据：`hongsukchoi/VideoMimic@cfded6d`（2026-12-07 核对），通读 `README.md`、`real2sim/README.md`、`real2sim/docs/commands.md`、`real2sim/process_video.sh`、`real2sim/preprocess_human.sh`、`real2sim/stage2_optimization/megahunter_optimization.py`、`real2sim/stage3_postprocessing/postprocessing_pipeline.py`、`real2sim/stage4_retargeting/robot_motion_retargeting.py`、`simulation/README.md`、`simulation/videomimic_gym/legged_gym/scripts/train.py`、`play.py`、`train_stage_1..4*.sh`、`legged_gym/envs/base/robot_deepmimic.py`、`legged_gym/envs/g1/g1_deepmimic.py`、`simulation/videomimic_rl/rsl_rl/runners/on_policy_runner.py` 及 `sim2real/README.md`、`sim2real/scripts/start_robot.sh`、`sim2real/videomimic_real/videomimic_inference_real.cpp`；未下载外部数据集或权重，亦未实际运行训练与真机部署。

## 关联页面

- [Imitation Learning (IL, 模仿学习)](../methods/imitation-learning.md) — 单目视频先形成机器人参考，再通过策略学习实现闭环跟踪；视频重建精度与控制效果应分开验证。

- [Motion Retargeting](../concepts/motion-retargeting.md)
- [CRISP](../methods/crisp-real2sim.md)
- [OmniRetarget](./paper-hrl-stack-03-omniretarget.md)
- [holosoma](./holosoma.md)
- [ZEST](./paper-zest.md) — 视频→多接触技能的工业对照（未开源）

## 参考来源

- [VideoMimic 仓库归档](../../sources/repos/videomimic.md)
- [OmniRetarget 论文基线表](../../sources/papers/omniretarget_arxiv_2509_26633.md)

## 推荐继续阅读

- 项目页：<https://videomimic.github.io/>
- GitHub：<https://github.com/hongsukchoi/VideoMimic>

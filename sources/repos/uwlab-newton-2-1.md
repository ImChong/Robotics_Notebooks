# UWLab 2.1：SGS 与 OmniReset 的 Newton 迁移

- **类型：** repo / simulator / RL / sim2real
- **机构：** 华盛顿大学（University of Washington）
- **代码：** https://github.com/UW-Lab/UWLab
- **固定版本：** [v2.1.2 / 4e73c085](https://github.com/UW-Lab/UWLab/tree/4e73c085e76e163b5c939596dae01fd046ae4d3a)（2026-12-27），[v2.1.0 发布说明](https://github.com/UW-Lab/UWLab/releases/tag/v2.1.0)（2026-12-21）
- **文档：** https://uw-lab.github.io/UWLab/main/source/publications/sgs/index.html · https://uw-lab.github.io/UWLab/main/source/publications/omnireset/index.html
- **权重：** https://huggingface.co/datasets/UW-Lab/uwlab-assets/tree/4cd46477cf9828cb3bca90a428515518fe246303/Policies
- **License：** 根目录 LICENCE 为 BSD-3-Clause；资产、权重、外部依赖分别核对授权。
- **核对范围：** 完整官方发布说明、README、VERSION、LICENCE；安装、SGS、OmniReset 总览、训练、任务创建、系统辨识和蒸馏部署指南；固定版本训练入口、任务注册、采样器、reset accumulator、rank layout、Newton 环境与导出入口；独立真机评估脚本入口及固定 HF 文件清单。未执行 GPU 或真机训练。
- **通读：** 已完成
- **核查日期：** 2026-12-29

## 发布和版本边界

v2.1.0 官方发布说明给出 Isaac Lab 3.1.0、Isaac Sim 6.3、Newton 1.9.0、MuJoCo Warp 4.1.0、Warp 1.20.1、Python 3.12。当前 main 的 VERSION 为 2.1.2；README 标注 RSL-RL 6.1.0，uwlab.sh 固定 Isaac Lab ea68a5be7af4e4bc6d8f9d8d24f51c2a189af278。旧 isaaclab2/v1.3.1 与 v2.0.0 的 reset banks、checkpoint 不可直接混用。

## 官方发布的训练吞吐（不是独立复现）

| 任务 | UWLab 2.0 PhysX env steps/s | UWLab 2.1 Newton MJWarp env steps/s | 发布倍率 |
|---|---:|---:|---:|
| Peg insertion | 24800 | 80000 | 3.2x |
| Cube stacking | 38700 | 163700 | 4.2x |
| Leg twisting | 7200 | 20500 | 2.9x |

各使用对应版本已发布 checkpoint、16384 环境进行训练测量。整数显示值复算为 3.226、4.230、2.847；报告倍率有舍入差异。不是 12 项平均加速、GPU 小时缩短倍数或相同成功率下训练时长比较。发布说明未列这三项的 GPU 型号/重复统计，不能外推到其他设备。

## 任务与权重

- 6 OmniReset：Peg、Leg、Drawer、Cube、Cupcake、Rectangle（共享点云 PPO，离线 validated reset banks）。
- 6 SGS NIST：Rod-Insert、Rectangular-Peg-Insert、Waterproof-Insert、BNC-Insert、Gear-Mesh、Nut-Thread（对称点云 PPO、SGS 和重力课程）。
- 两组均为 UR7e，每项推荐 4 x 16384 环境 = 65536；官方文档每卡 48GB（例如 L40S）。评估一张 GPU；6 个 RGB DAgger 学生（Peg/Leg/Drawer、Rod/Gear/Nut），推荐 2 x 512 环境、每卡 48GB。其余 6 项未列学生任务或权重。
- HF 固定 revision 4cd46477cf9828cb3bca90a428515518fe246303 的 Policies 文件清单核实 12 expert + 6 student model.pt，共 1,889,082,115 bytes；未下载运行权重。发布表（各约 1000 仿真回合）专家 OmniReset 99.4/99.7/95.6/99.8/98.9/99.7%；SGS Rod/Gear/Nut/Rectangular/Waterproof/BNC 99.5/97.5/93.5/99.4/99.4/96.9%；学生 Peg/Leg/Drawer/Rod/Gear/Nut 94.2/93.9/92.3/98.8/98.7/91.5%。这是 v2.1.0 发布数据，不是 2.1.2 独立复测，不是真机成功率。

## 源码入口与复现

| 模块 | 固定源码/入口 |
|---|---|
| SGS | scripts_v2/nist/train.py；source/uwlab_tasks/uwlab_tasks/manager_based/manipulation/nist/mdp/events.py |
| OmniReset | scripts_v2/tools/record_reset_states.py；scripts/reinforcement_learning/rsl_rl/train.py；omnireset/config/ur7e_robotiq_2f85 |
| 共同仿真 | manipulation/newton_env.py 的 AssemblyNewtonEnv；rel_osc_env_cfg.py 和 rl_state_cfg.py：dt=0.01s、decimation=10，即 100Hz 外部物理步/10Hz 策略，内层 solver substeps 另算 |
| 视觉蒸馏 | scripts/reinforcement_learning/rsl_rl/train.py --teacher_path；D415 腕部、D435 侧面 RGB，OVRTX kit-less 渲染、视觉随机化 |
| 回放及导出 | scripts/reinforcement_learning/rsl_rl/play.py 加载 checkpoint 并导出 exported/policy.pt 与 policy.onnx |
| 真机 | [独立 diffusion_policy 固定版本](https://github.com/UW-Lab/diffusion_policy/tree/2f0bea3fb40bb9b60b38a3193be75835de3868b3) 的 eval_real_robot.py；必须匹配校准、相机、控制契约，不能混用旧模型 |

SGS 训练 rank_layout 将 num_envs 解释为每 rank 数量；rank seed 和状态库隔离。reset_accumulator 碰撞检查、按 tag 平衡收集 32768 个状态，依据已结束 episode 的 success 更新每 slot 最近100次窗口（初始 0.5），beta_sampling_probs 默认 t=0.5、kappa=1、T=2，配置 eps=1e-4，multinomial 有放回抽取；RGB DAgger 配置关闭 SGS。碰撞 buffer 按本地 env 数量扩展；Newton 的接触约束与调速设置和旧 PhysX 不完全一致。

CPU 核验：运行原 rank_layout 和 size_collision_buffers 的四组断言（4 rank 总 65536、seed 与目录隔离、非法 rank 拒绝和 solver buffer 配置），70 个相关 Python 文件 AST 通过；没有 torch/Isaac Lab GPU 环境，未运行官方完整 SGS 单测、仿真 rollout 或真机。不可把静态/辅助逻辑测试当作训练复现。

## 关联原文

- [SGS 论文](../papers/sgs_arxiv_2610_12465.md)
- [OmniReset 论文](../papers/omnireset_arxiv_2603_15789.md)

## 独立移植（2026-12-29）

[Metamorphysics MMP SGS UWLab](mmp-sgs-uwlab.md) 使用原 UWLab 6caedf0 作螺母任务验收裁判，而训练在独立 CUDA 程序；不是 UWLab 2.1.2 本体版本自身提速或六任务普遍结果。

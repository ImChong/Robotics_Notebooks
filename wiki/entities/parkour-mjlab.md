---
type: entity
tags: [mjlab, reinforcement-learning, parkour, humanoid, quadruped, unitree-g1, unitree-go2, simulation]
status: complete
updated: 2026-12-12
project_id: yhx1203-parkour-mjlab
code: https://github.com/yhx1203/parkour_mjlab
summary: "Parkour MJLab 是基于 MJLab 的 G1 / Go2 强化学习代码库，包含 PHP teacher/student 训练、策略回放与 MuJoCo Sim2Sim。"
related:
  - ./paper-hrl-stack-22-perceptive-humanoid-parkour.md
  - ./unitree-g1.md
  - ../concepts/sim2real.md
  - ../tasks/locomotion.md
  - ../methods/reinforcement-learning.md
original:
  - ../../sources/repos/parkour_mjlab.md
sources:
  - ../../sources/repos/parkour_mjlab.md
---

# Parkour MJLab：G1 / Go2 跑酷强化学习代码库

## 一句话定义

Parkour MJLab 是社区 MJLab 强化学习仓，覆盖 G1 PHP 教师和学生训练，以及 Go2 PIE、G1 障碍等独立任务。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PHP | Perceptive Humanoid Parkour | 代码库中对人形 G1 进行感知跑酷训练的 teacher/student 任务 |
| RL | Reinforcement Learning | 通过环境交互优化策略的训练范式 |
| ONNX | Open Neural Network Exchange | README 中用于导出 student policy 的模型格式 |
| SDK2 | Unitree SDK 2 | G1 Stair Sim2Sim 示例使用的宇树接口 |

## 为什么重要

它把同一项目中的多个任务入口放在一起，不必把 PHP 的官方结果与社区代码的复现结果混为一谈。

## 代码库包含什么

| 机器人 / 任务 | README 中的能力 | 读法 |
|---|---|---|
| Unitree G1 · PHP | 训练五类 teacher、蒸馏 student、回放与导出 ONNX | 基于 PHP 官方开放的训练动作数据重新实现训练与仿真入口 |
| Unitree Go2 · PIE | 训练、回放、深度可视化与 MuJoCo Sim2Sim | 与 G1 PHP 是同一仓库内的另一组任务 |
| G1 · AMP + Parkour | MuJoCo Sim2Sim 与手柄切换 | README 提供部署/仿真入口 |
| G1 · Stair | SDK2 与 MuJoCo Sim2Sim | README 提供仿真服务器与控制器的双进程启动示例 |

## PHP 的训练与回放入口

README 将 PHP 训练拆成两级：先分别训练 locomotion、low-step、high-step、low-climb、high-climb 五个 teacher，再把五个 teacher checkpoint 传给 student 进行蒸馏。student 可按 `--php-skill` 选择技能回放；仓库还提供 ONNX 导出和基于 MuJoCo 的三障碍场景 Sim2Sim。

README 中的迭代次数和 `model_23000.pt` 文件名来自示例命令，不代表这些参数是论文复现实验的标准配置，也不能单独证明 checkpoint 已发布。训练动作数据需从 [PHP 官方 release](https://github.com/amazon-far/php_parkour/releases/tag/training-motion-examples-v1) 获取。

## 开源状态与复现边界

- 当前固定提交的项目原始代码和文档采用 Apache-2.0；模型权重授权仅及 logs/LICENSE 明列的文件，外部动作数据另看原许可证。
- 当前固定提交树含五份 PHP 教师权重与 G1 CREF 权重；学生 checkpoint 虽在 logs/LICENSE 的授权清单内，但此固定树未列出对应 .pt 或 .onnx。
- README 描述的是训练、回放和 Sim2Sim 的命令入口。本次只核对了仓库页面与 README，未安装环境、运行训练或验证真机部署。
- 五类 teacher 和 student 所需的模型、配置、动作数据需按 README 分别准备；不能把“有训练入口”理解为完整预训练资产已随代码发布。

## 关联页面

- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md) — 区分 teacher/student 训练、策略回放与导出的职责，不把 Sim2Sim 回放当作重新训练。
- [楼梯与障碍 Locomotion（感知 / 盲走中心节点）](../tasks/stair-obstacle-perceptive-locomotion.md) — G1/Go2 跑酷需在障碍几何与感知条件变化下验证通过率和恢复能力。

此仓库致谢并引用 [Amazon FAR 的 PHP 官方实现](https://github.com/amazon-far/php_parkour)，并复用官方发布的训练动作数据，但其训练和 MuJoCo Sim2Sim 入口由此仓库独立提供。因此本节点描述的是一个覆盖多个任务的 MJLab 代码库；论文方法和官方实现仍以 [PHP 主实体](./paper-hrl-stack-22-perceptive-humanoid-parkour.md) 为准。

## 核心原理

训练器从任务 ID 解析环境、RL 配置和 runner，再创建仿真环境；PHP 学生路径在训练时依赖多个教师权重，环境和任务专属蒸馏配置共同决定运行契约。

## 源码运行时序图

入口：`python -m scripts.train Unitree-G1-PHP-Student --agent.teacher-checkpoint-files=...`（PHP 学生蒸馏训练；教师训练、回放、MuJoCo Sim2Sim 入口未画，分别为 `scripts.train Unitree-G1-PHP-<技能>-Teacher`、`scripts.play`、`deploy.php.sim2sim.run_mujoco`）

```mermaid
sequenceDiagram
    participant U as 用户
    participant T as scripts/train.py main
    participant L as launch_training 与 run_train
    participant E as mjlab ManagerBasedRlEnv 与 RslRlVecEnvWrapper
    participant R as src/tasks/php/rl/runner.py PhpStudentRunner
    participant A as src/tasks/php/rl/dagger_ppo.py PhpDaggerPPO
    participant M as 五个冻结教师网络

    U->>T: python -m scripts.train Unitree-G1-PHP-Student
    T->>T: 任务名以 Unitree-G1-PHP- 开头则设置 PHP_ONLY 并导入 src.tasks 注册任务
    T->>L: TrainConfig.from_task 后调用 launch_training
    L->>L: 创建 logs/rsl_rl 下的日志目录并设置 MUJOCO_GL=egl
    L->>L: 单卡直接调用 run_train；多卡经 torchrunx 启动
    L->>E: 构造 ManagerBasedRlEnv 并包装为 RslRlVecEnvWrapper
    L->>R: load_runner_cls 得到 PhpStudentRunner 并实例化
    R->>R: 父类初始化后读取 teacher_checkpoint_files
    R->>R: load_teachers 按五个技能顺序检查 php_version 与结构
    R->>M: experts[i].load_state_dict 加载并冻结教师
    L->>R: runner.learn(max_iterations)
    R->>R: 检查五个教师均已 loaded，否则报错
    Note over R,A: 下列 act 与 update 由 mjlab 基类 learn 调用（该基类未在本仓库中读取）
    loop 每轮 rollout
        R->>A: act(obs)
        A->>M: teacher(obs) 得到 teacher_actions
        A->>A: 按 phase_bin 从 gate 表取 ppo_gate
        A->>A: 调用 PPO.act 得到学生动作
        A->>A: 用学生动作与教师动作的残差更新 gate
    end
    R->>A: update()
    A->>A: 计算 value、surrogate、entropy、dagger 与 total 损失
    A->>A: 经 hybrid_loss 合并 PPO 与 DAgger 项后更新学生参数
```

图依据：yhx1203/parkour_mjlab@0e2cb60，读过 README.md、scripts/train.py、scripts/play.py、src/tasks/php/config/g1/__init__.py、src/tasks/php/rl/runner.py（部分）、src/tasks/php/rl/dagger_ppo.py（部分）、deploy/php/sim2sim/run_mujoco.py（部分）、deploy/php/sim2sim/policy_runtime.py（函数清单）、deploy/php/sim2sim/export_student_onnx.py（函数清单）、scripts/play_php.py（函数清单）。mjlab 基类 learn、env.step 与 update 的内部调用链未在本仓库读取，图中仅画到本仓库覆盖的调用。

## 局限与风险

将教师发布权重、外部动作数据及学生回放示例文件分别管理；代码可构建与原论文指标的复现是两个验收项。

## 工程实践

**固定版本核对。** [4d10c8ec](https://github.com/yhx1203/parkour_mjlab/tree/4d10c8ec70be2825a12a97155cf6670262172fc5)：训练入口先按任务加载环境、RL 配置及 runner，再装配 MJLab 环境。固定提交树含五个 PHP 教师 checkpoint 和 G1 CREF 权重；不由此推断学生回放示例 checkpoint 已随仓发布。

## 参考来源

- [Parkour MJLab 仓库归档](../../sources/repos/parkour_mjlab.md)
- [Parkour MJLab README](https://github.com/yhx1203/parkour_mjlab/blob/main/README.md)
- [PHP 论文与官方实现归档](../../sources/repos/php_parkour.md)
- [PHP 官方 training motion release](https://github.com/amazon-far/php_parkour/releases/tag/training-motion-examples-v1)
- 用户提供的截图（含仓库作者关于训练权重的评论；未提供原帖 URL）
- 源码核对（2026-11-02）：yhx1203/parkour_mjlab@0e2cb60，读过 README.md、scripts/train.py、scripts/play.py、src/tasks/php/config/g1/__init__.py、src/tasks/php/rl/runner.py、src/tasks/php/rl/dagger_ppo.py、deploy/php/sim2sim/run_mujoco.py；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [PHP 论文与方法分析](./paper-hrl-stack-22-perceptive-humanoid-parkour.md)
- [PHP 官方仓库](https://github.com/amazon-far/php_parkour)
- [MJLab](https://github.com/mujocolab/mjlab)

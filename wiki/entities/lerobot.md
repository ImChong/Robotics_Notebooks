---
arxiv: "2602.22818"
code: https://github.com/huggingface/lerobot

type: entity
status: complete
title: LeRobot (Hugging Face)
tags: [framework, robot-learning, open-source, dataset, huggingface]
summary: "LeRobot 是 Hugging Face 的开源机器人学习框架（PyTorch，Apache 2.0）：GitHub 仓提供采集、训练、评测、部署的库与 CLI，Hugging Face Hub 分发策略权重、演示数据集和仿真环境；原生支持 SO-100/101 等低成本机械臂。"
updated: 2026-12-26
related:
  - ./other-hand.md
  - ./paper-smolvla.md
  - ./stringman.md
  - ./flux-3-action.md
  - ../overview/robot-opensource-algorithms-compendium-wechat.md
  - ../concepts/lerobot-envhub.md
  - ../concepts/lerobot-dataset-v3.md
  - ../comparisons/hdf5-mcap-lerobot-data-formats.md
  - ../concepts/hdf5-file-format.md
  - ../entities/mcap-log-format.md
  - ./paper-imitator-game.md
  - ./paper-evo1-lightweight-vla.md
  - ./paper-openvla.md
  - ./lingbot-vla-v2.md
  - ./lingbot-vla.md
  - ./openlet.md
  - ./letools.md
  - ./lw-benchhub-tour.md
  - ./isaac-lab-arena.md
  - ./paper-ros2smolvla.md
  - ./perceptron-isaac-05.md
  - ./rebot-devarm.md
  - ./carm-lerobot.md
  - ../overview/navigation-slam-autonomy-stack.md
  - ../methods/vla.md
  - ../concepts/model-hardware-standard.md
  - ../concepts/llm-robotics-control-interfaces.md
  - ./isaac-teleop.md
  - ./lerobot-humanoid.md
  - ./xbotics-embodied-ai-handbook.md
  - ./fluxvla-engine.md
sources:
  - ../../sources/models/smolvla-base.md
  - ../../sources/sites/lerobot-official-docs-20261225.md
  - ../../sources/repos/lerobot.md
  - ../../sources/sites/lerobot-envhub-docs.md
  - ../../sources/sites/lerobot-dataset-v3-docs.md
  - ../../sources/sites/lerobot-huggingface-org.md
  - ../../sources/courses/robot_learning_tutorial_arxiv_2510_12403.md
  - ../../sources/papers/fluxvla_arxiv_2609_17210.md
original:
  - ../../sources/sites/lerobot-official-docs-20261225.md
  - ../../sources/repos/lerobot_reading_readme_c7.md
---

# LeRobot (Hugging Face)

## 一句话定义

LeRobot 是 Hugging Face 的开源机器人学习框架：以统一 `Robot` 接口、LeRobotDataset 数据格式和 Hub 分发，把示范采集、策略训练、仿真评测、真机部署串成一条链。

**LeRobot** 是 Hugging Face 维护的开源机器人学习框架（PyTorch，Apache 2.0）：用一套库和命令行走完 **采集示范 → 训练策略 → 仿真评测 → 真机部署**，训练好的权重、数据集和仿真环境都放在 Hugging Face Hub 上共享复用。官方定位侧重 **模仿学习与强化学习**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| IL / RL | Imitation Learning / Reinforcement Learning | LeRobot 官方定位的两条主线 |
| ACT | Action Chunking Transformer | 一次预测一段动作的序列策略，常与 ALOHA 配套 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略模型族，如 π0、SmolVLA |
| HF Hub | Hugging Face Hub | 模型、数据集、仿真环境与 Spaces 的托管分发平台 |
| EnvHub | Environment Hub | 从 Hub 仓里的 `env.py` 动态加载仿真环境，见 [LeRobot EnvHub](../concepts/lerobot-envhub.md) |
| Sim2Real | Simulation to Real | 把仿真里训练 / 评测的策略迁移到真机 |

[Stringman](./stringman.md) 是接入 LeRobot 的房间尺度绳索机器人，可通过遥操作采集示范并训练抓取策略。

## 为什么重要

- **一个库走完全流程：** 不用自己拼采集脚本、训练代码和部署胶水；`lerobot-record` 录示范、`lerobot-rollout` 在真机上跑策略，两条命令共用同一套机器人与相机配置。
- **权重和数据可以直接复用：** 别人上传到 Hub 的 checkpoint 一行 `--policy.path` 就能拉下来微调或部署，常被称作「机器人领域的 Transformers」。
- **入门成本低：** 原生支持 SO-100/101、Koch 等低成本开源机械臂，个人也能复现从采数到部署的完整闭环。
- **格式成了事实标准：** 越来越多的 VLA、数据集和仿真基准直接发布 LeRobot 格式或 LeRobot 集成（见下文「生态」一节），学会它等于拿到了读这些项目的通用接口。

## 核心原理

三个解耦抽象撑起整条流程（据 README）：`Robot` 类把控制逻辑与硬件分开（`connect` → `get_observation` → `select_action` → `send_action`）；LeRobotDataset 用 Parquet + MP4 统一数据；策略以纯 PyTorch 实现、由 `lerobot-train` 的配置驱动。第三方硬件按 `lerobot_robot_*` 等包名自动发现。具体组成见下节。

## 由哪几部分组成

- **数据集（LeRobotDataset）**：存储和加载机器人演示数据。**v3.0** 为 Parquet shard + 分相机 MP4 + 关系型 `meta/`（多 episode  per 文件、Hub 流式、`finalize()` 推送）；详见 [LeRobotDataset v3.0](../concepts/lerobot-dataset-v3.md)。`LeRobotDataset("lerobot/...")` 从 Hub 缓存或流式读取
- **策略库**：内置主流策略实现。模仿学习：ACT、[Diffusion Policy](../methods/diffusion-policy.md)、VQ-BeT；强化学习：HIL-SERL、TDMPC；VLA：π0 / π0.5、GR00T N1.7、SmolVLA、XVLA、Evo-1；世界模型：VLA-JEPA、FastWAM
- **硬件接口**：统一的 `Robot` 类连接电机、相机和真机。原生：SO-100/101、LeKiwi、Koch、HopeJR、Reachy2、OpenARM、Unitree G1、reBot B601 等；第三方包按 `lerobot_robot_*` / `lerobot_teleoperator_*` / `lerobot_camera_*` 命名即可被自动发现。开源 **12-DoF 双足** [LeRobot Humanoid](./lerobot-humanoid.md) 在独立四仓提供 BOM/CAN 运行时与 MJLab 训练，并经 `lerobot_humanoid_lerobot_integration` 接入本框架
- **仿真评测**：`lerobot-eval` 跑闭环评测。内置 LIBERO、Meta-World 等 `--env.type`；也可从 Hub 拉取第三方环境（EnvHub），见 [LeRobot EnvHub](../concepts/lerobot-envhub.md)

## 代码在 GitHub，权重和数据在 Hub

- [github.com/huggingface/lerobot](https://github.com/huggingface/lerobot)：Python 包、CLI（`lerobot-record` / `lerobot-train` / `lerobot-eval` / `lerobot-rollout`）、硬件驱动、策略源码。适合：安装、训练、改代码
- [huggingface.co/lerobot](https://huggingface.co/lerobot)：预训练权重、演示数据集、EnvHub 环境仓、Spaces 可视化。适合：找 checkpoint、下数据、在线看数据
- [官方文档](https://huggingface.co/docs/lerobot/index)：安装、硬件接线、各 CLI 参数。适合：照着跑具体命令

```mermaid
flowchart LR
  rec["采集示范<br/>lerobot-record + 遥操作"] --> ds["数据集<br/>LeRobotDataset"]
  ds --> train["训练<br/>lerobot-train"]
  train --> ckpt["策略权重"]
  ckpt --> eval["仿真评测<br/>lerobot-eval / EnvHub"]
  ckpt --> deploy["真机部署<br/>lerobot-rollout --policy.path"]
  ds <-.上传 / 下载.-> hub[("HF Hub")]
  ckpt <-.上传 / 下载.-> hub
```

## 典型上手路径

- [从最小闭环入门机器人](article-zane-hub-robotics-entry-closed-loop.md)：从仿真与遥操基线走到 ACT，再看是否有必要上更大的策略。

下面四步对应上图，参数只写出关键项，完整用法以 [官方文档](https://huggingface.co/docs/lerobot/index) 为准：

```bash
# 1. 遥操作录示范（SO-101 主从臂为例）
lerobot-record --robot.type=so101_follower --teleop.type=so101_leader ...

# 2. 从 Hub 上的预训练权重微调
lerobot-train --policy.path=lerobot/smolvla_base ...

# 3. 在内置仿真基准上评测
lerobot-eval --policy.path=lerobot/pi0_libero_finetuned \
  --env.type=libero --env.task=libero_object --eval.n_episodes=10

# 4. 真机跑策略：用 rollout 命令加载策略
lerobot-rollout --strategy.type=base --robot.type=so100_follower --policy.path=<checkpoint> ...
```

PyPI 0.7.0 起，`lerobot-record` 只做数据采集，不再做策略推理；真机部署统一用 `lerobot-rollout`，它支持 `--strategy.type`（base / sentry / highlight / dagger / episodic）和 `--inference.type`（sync / rtc / remote，remote 配合 `lerobot-policy-server`）。生态里较早的项目文档写的 `lerobot-record --policy.path` 部署方式，对应的是旧版本。

没有真机时，可以只做 2、3 两步：下载 Hub 上的数据集和权重，在 LIBERO 等仿真基准上训练和评测。

## 源码运行时序图

以下时序图对照 `huggingface/lerobot`（`main` 分支）[`pyproject.toml`](https://github.com/huggingface/lerobot/blob/main/pyproject.toml) 声明的 4 个核心 CLI 入口脚本与基类核对，覆盖「采集 → 训练 → 仿真评测 → 真机部署」主路径：

- [`src/lerobot/scripts/lerobot_record.py`](https://github.com/huggingface/lerobot/blob/main/src/lerobot/scripts/lerobot_record.py)（`lerobot-record`）
- [`src/lerobot/scripts/lerobot_train.py`](https://github.com/huggingface/lerobot/blob/main/src/lerobot/scripts/lerobot_train.py)（`lerobot-train`）
- [`src/lerobot/scripts/lerobot_eval.py`](https://github.com/huggingface/lerobot/blob/main/src/lerobot/scripts/lerobot_eval.py)（`lerobot-eval`）
- [`src/lerobot/scripts/lerobot_rollout.py`](https://github.com/huggingface/lerobot/blob/main/src/lerobot/scripts/lerobot_rollout.py)（`lerobot-rollout`）
- [`src/lerobot/robots/robot.py`](https://github.com/huggingface/lerobot/blob/main/src/lerobot/robots/robot.py)（`Robot` 硬件抽象）

```mermaid
sequenceDiagram
    autonumber
    actor User as 开发者/操作员
    participant Rec as lerobot_record.py<br/>record / record_loop
    participant Robot as robot.py<br/>Robot + Teleoperator
    participant DS as LeRobotDataset
    participant Train as lerobot_train.py<br/>train / update_policy
    participant Eval as lerobot_eval.py<br/>eval_main / rollout
    participant Roll as lerobot_rollout.py<br/>rollout / Strategy

    User->>Rec: lerobot-record (--robot / --teleop / --dataset)
    Rec->>Robot: make_robot_from_config() + robot.connect()
    loop 每个 episode (record_loop)
        Rec->>Robot: robot.get_observation() + teleop.get_action()
        Rec->>Robot: robot.send_action(robot_action_to_send)
        Rec->>DS: dataset.add_frame(frame)
    end
    Rec->>DS: dataset.save_episode() / dataset.finalize()

    User->>Train: lerobot-train (--dataset / --policy)
    Train->>DS: make_train_eval_datasets() + make_dataloaders()
    Train->>Train: make_policy() + make_pre_post_processors() + make_optimizer_and_scheduler()
    loop 训练步 (step < cfg.steps)
        Train->>DS: next(dl_iter)
        Train->>Train: update_policy(): policy(batch) -> accelerator.backward(loss) -> optimizer.step()
        opt 触发评测/存盘
            Train->>Train: save_checkpoint()
            Train->>Eval: eval_policy_all(envs, eval_policy_model, ...)
        end
    end

    User->>Eval: lerobot-eval (--policy.path / --env.type)
    Eval->>Eval: make_env() + make_policy() -> eval_policy_all()
    loop rollout (not all done)
        Eval->>Eval: env_preprocessor -> preprocessor -> policy.select_action(observation)
        Eval->>Eval: postprocessor -> env_postprocessor -> env.step(action_numpy)
    end

    User->>Roll: lerobot-rollout (--strategy.type / --inference.type)
    Roll->>Roll: build_rollout_context(cfg) + create_strategy(cfg.strategy)
    Roll->>Robot: strategy.setup(ctx) 连接 Robot/Policy
    Roll->>Robot: strategy.run(ctx) / InteractiveSession.run() 闭环推理控制
    Roll->>Robot: strategy.teardown(ctx)
```

## Hub 上先看什么

组织页 [huggingface.co/lerobot](https://huggingface.co/lerobot) 规模约 56 个模型、187 个数据集、11 个 Collections、9 个 Spaces（2026-07 数据），另有 `lerobot/robot-urdfs` 机器人 URDF 资产。

| 类别 | 示例 | 说明 |
|------|------|------|
| **VLA 预训练** | `lerobot/pi0_base`、`lerobot/pi05_base` | π 系基础权重，微调起点 |
| **世界–动作模型** | `lerobot/fastwam_base`、VLA-JEPA 系列 | 以 Collections 打包，偏研究；社区另有 [LaWAM](./paper-lawam.md) |
| **低成本臂 checkpoint** | `lerobot/MolmoAct2-SO100_101-LeRobot` | SO-100/101 可直接部署 |
| **社区后训练** | `lerobot/lingbot_va_*` | 与 [LingBot-VLA 2.0](./lingbot-vla-v2.md) 同源 |
| **任务示范** | `lerobot/folding_latest` | 叠衣等端到端真机策略 |
| **Spaces** | LeLab、Visualize Dataset (v2.0+) | 不装环境也能在浏览器里看数据 |

组织页还收录了 **Robot Learning: A Tutorial**。教程从经典模型式机器人学的边界过渡到强化学习、模仿学习和通用策略；章节导读、Figure 8/9 说明及一手引用见[来源归档](../../sources/courses/robot_learning_tutorial_arxiv_2510_12403.md)，可配合 [模仿学习](../methods/imitation-learning.md) 主线阅读。

## 生态：谁在用 LeRobot

LeRobot 的很多价值在于别人接进来的东西。下面按「你想做什么」分组。

### 换一台机器人

- [LeRobot Humanoid](./lerobot-humanoid.md)：Hugging Face 系 **12-DoF 双足** DIY 平台（hardware + runtime + MJLab 训练 + 动力学辨识四仓）；RobStride CAN、Pi 5 机载、LeRobot 数据集与部署接口
- [unitree_lerobot](./unitree-lerobot.md)：Unitree 官方改版，适配 G1 双臂灵巧手采数 / 训练 / 测试；常与 [xr_teleoperate](./xr-teleoperate.md)、[unitree_sim_isaaclab](./unitree-sim-isaaclab.md) 组成官方模仿学习闭环（组织导航见 [Unitree](./unitree.md)）
- [LeTools](./letools.md)：乐聚 Kuavo 官方改版，rosbag 转 LeRobot Dataset v3，统一训 ACT / π / GR00T / LingbotVLA；数据对接 [LET-Base](./let-base-dataset.md) 与 [REAL-I](./icra-2026-real-i.md)
- [reBot-DevArm](./rebot-devarm.md)：Seeed B601 桌面臂，官方 Wiki 有 LeRobot 入门教程；适合要 >1 kg 负载又想沿用 LeRobot 格式
- [carm-lerobot](./carm-lerobot.md)：视源 CARM A3 官方 fork（LeRobot 0.5.1），网页手柄 `a3_leader` 采数，支持 ACT 至 π0.5 / WALL-OSS 真机推理；依赖 `pip install carm`
- [ROS2SmolVLA](./paper-ros2smolvla.md)：用 Docker 把 `lerobot-record` / `lerobot-train` 接到 ROS 2 Jazzy + UR10e 工业臂；权重与 349 条 episode 数据已开源
- [ROBOTIS](./robotis.md)：[Cyclo Intelligence](./cyclo-intelligence.md) 把 LeRobot 作为 Docker 策略容器里的推理后端（ACT / SmolVLA / π₀），由行为树管理加载与停止；[`lerobot_robot_ros2_zenoh`](https://github.com/ROBOTIS-GIT/lerobot_robot_ros2_zenoh) 插件可在本机不装 ROS 2 的情况下经 Zenoh 接关节话题

### 采集或转换数据

- [HandUMI](./handumi.md)：可穿戴手持接口，不需要目标机器人就能采双臂示范，导出 LeRobot v3 兼容数据后再重定向到 PiPER、OpenArm 等夹爪臂
- [Isaac Teleop](./isaac-teleop.md)：NVIDIA 遥操作框架，数据接口与 LeRobot 互操作；Isaac Lab XR 采数经 HDF5 转 LeRobot，是 [Isaac GR00T](./isaac-gr00t.md) 后训练的官方入口之一
- [RIO](./robot-io-rio.md)：专注本机实时 I/O 与异步推理，可导出 LeRobot / DROID 格式进入训练；二者分管「采集部署」与「数据训练」
- [Imitator Game / IG-10K](./paper-imitator-game.md)：人视频模仿基准，以 LeRobot 0.5.0 格式发布 2 万余组人–机配对，附 `h5_to_lerobot` 转换脚本
- [RoboFlywheel](./roboflywheel.md)：阿里的开放数据基础设施，把多源数据统一到 LeRobot v2.1
- [Tnkr](./tnkr.md)：管理整机项目的 CAD、线束与代码版本；训练数据常导出为 LeRobot 格式

- [Argus（Pantheon）](./pantheon-argus.md)：在 LeRobot 数据采集后增加 VLM 稠密标注与确定性质量审计，区分演示失误与录制故障，并标出目标完成区间。

### 用新的策略模型

- [Evo-1](./paper-evo1-lightweight-vla.md)：0.77B 轻量 VLA，已并入官方主仓；SO-100/101 可直接 `lerobot-record --policy.path` 部署
- [FLUX 3 Action](./flux-3-action.md)：Black Forest Labs 的世界–动作模型，SO-101 任务 LoRA 走 LeRobot 集成
- [Perceptron Isaac 0.5](./perceptron-isaac-05.md)：以 LeRobot 子模块提供 `policy.type=perceptron_isaac`；代码已开源，但截至 2026-09 Hub 权重仍标 COMING SOON。注意不是 NVIDIA 的 [Isaac GR00T](./isaac-gr00t.md)
- [GR00T Drifting](./paper-groot-drifting-action-head.md)：社区 fork（`RealManShao/lerobot@feat/drif-ov`），把 GR00T N1.7 动作头换成单步版本，换来更快推理但成功率下降

### 在仿真里评测

- [LW BENCHHUB TOUR](./lw-benchhub-tour.md)：光轮厨房双臂任务，用 `lerobot-eval` + EnvHub（`LightwheelAI/lw_benchhub_env`）评测 SmolVLA
- [Isaac Lab-Arena](./isaac-lab-arena.md)：NVIDIA GPU 仿真任务经 `nvidia/isaaclab-arena-envs` 发布到 EnvHub

### 加速训练或换硬件部署

- [OpenVINO](./openvino.md)：Intel 运行时官方支持导出 LeRobot 模型，在 Intel CPU / GPU / NPU 上跑控制环
- [LoongForge](./cn-os-loongforge.md)：百度百舸的训练加速框架，直接读 LeRobot 数据集微调 Pi0.5、GR00T、xVLA 等，官方称吞吐最高约 4.38×；训完仍可回到 Hub + `lerobot-record` 部署

### 跟着课程或竞赛练手

- [NVIDIA SO-101 Sim2Real 实验](./nvidia-so101-sim2real-lab-workflow.md)：用 `lerobot-record` 采少量真机示范，与 Isaac Lab 仿真示范混合训练
- [Learning to Fold / LeHome](./paper-lehome-learning-to-fold.md)：ICRA 2026 竞赛方案，在 SO-ARM101 上开源采集–训练–推理全链路与仿真 / 真机权重
- [Xbotics 具身指南](../../sources/repos/xbotics-embodied-guide.md)：Xbotics 社区的具身智能学习路线，把 LeRobot 列为开源真机部署的核心框架

## README 模型清单（32 个，2026-11-05 核对）

README 的 SOTA 模型表（固定提交 `9e5ee98`）逐项对应独立详情节点；每个节点含流程图与 LeRobot 源码运行时序图，并标注 LeRobot 实现与论文的差异。QC-FQL 在上游仍为 coming soon，无文档与代码，暂无节点。

| 类别 | 模型 | 详情节点 |
|------|------|----------|
| 模仿学习 | ACT | [paper-act](./paper-act.md) |
| 模仿学习 | Diffusion | [paper-diffusion-policy](./paper-diffusion-policy.md) |
| 模仿学习 | VQ-BeT | [paper-vq-bet-behavior-generation-latent-actions](./paper-vq-bet-behavior-generation-latent-actions.md) |
| 模仿学习 | Multitask DiT Policy | [multitask-dit-policy](./multitask-dit-policy.md) |
| 强化学习 | HIL-SERL | [paper-rcl-2410-21845-precise-and-dexterous-robotic-manipulation-via-h](./paper-rcl-2410-21845-precise-and-dexterous-robotic-manipulation-via-h.md) |
| 强化学习 | TDMPC | [paper-tdmpc-temporal-difference-model-predictive-control](./paper-tdmpc-temporal-difference-model-predictive-control.md) |
| 强化学习 | QC-FQL | 暂无（coming soon） |
| VLA | Pi0 | [paper-pi0](./paper-pi0.md) |
| VLA | Pi0Fast | [paper-rcl-2501-09747-fast-efficient-action-tokenization-for-vision-la](./paper-rcl-2501-09747-fast-efficient-action-tokenization-for-vision-la.md) |
| VLA | Pi0.5 | [paper-pi05-open-world-vla](./paper-pi05-open-world-vla.md) |
| VLA | OpenGalaxea G0.5 | [paper-galaxea-g05](./paper-galaxea-g05.md) |
| VLA | FineART-VLA | [paper-fineart-vla](./paper-fineart-vla.md) |
| VLA | GR00T N1.7 | [paper-gr00t-n1-7](./paper-gr00t-n1-7.md) |
| VLA | SmolVLA | [paper-smolvla](./paper-smolvla.md) |
| VLA | XVLA | [paper-x-vla](./paper-x-vla.md) |
| VLA | EO-1 | [paper-eo1](./paper-eo1.md) |
| VLA | MolmoAct2 | [paper-molmoact2](./paper-molmoact2.md) |
| VLA | LingBot-VLA 2.0 | [lingbot-vla-v2](./lingbot-vla-v2.md) |
| VLA | WALL-OSS | [cn-os-wall-x](./cn-os-wall-x.md) |
| VLA | Wall-OSS-0.5 | [paper-wall-oss-0-5](./paper-wall-oss-0-5.md) |
| VLA | EVO1 | [paper-evo1-lightweight-vla](./paper-evo1-lightweight-vla.md) |
| VLA | DM05 | [dexmal-dm05](./dexmal-dm05.md) |
| 世界模型 | VLA-JEPA | [paper-sa-2602-10098-vla-jepa-enhancing-vision-language-action-model](./paper-sa-2602-10098-vla-jepa-enhancing-vision-language-action-model.md) |
| 世界模型 | LingBot-VA | [paper-sa-2601-21998-lingbot-va-causal-video-action-world-model-for-g](./paper-sa-2601-21998-lingbot-va-causal-video-action-world-model-for-g.md) |
| 世界模型 | FastWAM | [paper-fast-wam](./paper-fast-wam.md) |
| 世界模型 | Long-WAM | [paper-long-wam-scaling-context](./paper-long-wam-scaling-context.md) |
| 世界模型 | LaWAM | [paper-lawam](./paper-lawam.md) |
| 世界模型 | FLUX 3 Action | [flux-3-action](./flux-3-action.md) |
| 世界模型 | Cosmos3 | [cosmos-3](./cosmos-3.md) |
| 奖励模型 | SARM | [paper-sarm](./paper-sarm.md) |
| 奖励模型 | TOPReward | [paper-topreward](./paper-topreward.md) |
| 奖励模型 | Robometer | [paper-robometer](./paper-robometer.md) |

## 与相邻工具怎么分工

- **ROS 2：** [ROS 2](../concepts/ros2-basics.md) 是分布式中间件，LeRobot 是数据驱动的端到端学习框架；两者可以并用（如上文 ROS2SmolVLA、ROBOTIS 的做法）：ROS 2 管通信，LeRobot 管数据与策略。
- **DimOS：** [DimOS](./dimensionalos-dimos.md) 负责现场模块编排、SLAM 导航和自然语言控制，与 LeRobot 的「数据集 + 策略训练」正交，常见分层是「训练用 LeRobot、集成用 DimOS / ROS」。
- **FluxVLA Engine：** [FluxVLA Engine](./fluxvla-engine.md)（arXiv:2609.17210）是逐际开源的配置驱动 VLA 工程平台，覆盖数据集、多策略族训练、仿真评测与 RTC 真机推理；与 LeRobot 同属「数据→策略→部署」一站式框架，选型时重点对照数据格式互操作与真机 operator 接口。
- **Model Hardware Standard（MHS）：** Anthropic 的 [MHS](../concepts/model-hardware-standard.md) 让 agent 发现并操作真实设备，Hugging Face 称会加进 LeRobot；截至 2026-09 仍是研究预览、规范与 SDK 未开源，暂不能当依赖。

## 工程实践

- 安装：`pip install lerobot` 后 `lerobot-info`，再按需装 extras（`lerobot[dataset]`、`lerobot[training]`、`lerobot[core_scripts,feetech]`）。
- 训练前查官方 Compute Hardware Guide 的 GPU / 内存需求与预期训练时间；真机部署用 `lerobot-rollout`。
- 自有机器人：实现 `Robot` 接口，或安装社区 `lerobot_robot_*` 插件；浏览器端可用 LeLab 免 CLI 操作 SO 臂。

## 现行 rollout 策略与控制节拍

官方动态 main 文档（2026-12-25 查看）将遥操作、记录、训练、部署统一为工具链；v3 数据集可流式训练。新版 `lerobot-rollout` 在 CLI 入口构建 context，再创建 strategy、setup、run 或交互式 session，finally teardown；失败标记转为非零退出，不等于硬件已达工艺验收。

| 运行策略 | 记录/操作边界 |
|---|---|
| Base | 自主执行，不录制 |
| Sentry | 连续记录并可定期上传；episode 分割不代表机器人重置 |
| Highlight | 环形缓冲按事件保存；阻塞保存前暂停并使异步动作失效 |
| DAgger | 人工纠正窗口记录，或同时记录自主段，带 intervention 标签 |
| Episodic | 每段记录及可选人工复位 |

官方 `fps` 默认30，`interpolation_multiplier` 是每个策略动作对应的机器人命令数，命令目标频率= fps × N；这是参数目标，不是模型稳定推理或电机反馈频率。实际 cadence 日志检查 loop Hz、over-budget、starved、infer latency；异步策略应遵循 dispatch/hold 约束，软件 hold 不保证静止或抓持。未运行或上传。

## 局限

- 策略清单增长快，README 表中的模型成熟度不一（如 QC-FQL 仍为 coming soon），LeRobot 实现与原论文可能有差异。
- CLI 随版本变动大（如 `lerobot-record` 与 `lerobot-rollout` 分工变化），旧教程命令可能失效。
- EnvHub 需 `trust_remote_code`，有执行外部代码的风险；第三方插件质量由社区维护。
- 本页未逐篇核对 README 链接的各策略文档与源码（推断：细节以各详情节点为准）。

## 常见误区

- **只看 GitHub、不看 Hub：** 很多可部署 checkpoint 只发布在 `huggingface.co/lerobot`，复现论文或官方 demo 先查 Hub 的 Models / Collections。
- **把 Hub 当训练平台：** Spaces 适合看数据和演示，正式训练仍在本地或集群上用 GitHub 仓的 CLI。
- **随手加载 Hub 环境：** EnvHub 环境需要 `trust_remote_code=True`，等于执行别人的代码；先读 `env.py` 并钉住 commit，见 [LeRobot EnvHub](../concepts/lerobot-envhub.md)。
- **混用数据格式版本：** 生态里 v2.1 与 v3 并存（如 Evo-1、RoboFlywheel 用 v2.1，LeTools、HandUMI 用 v3），字段与 shard 布局不同；应用官方 `convert_dataset_v21_to_v30` 或阅读 [v3 格式页](../concepts/lerobot-dataset-v3.md)；上传前 **`finalize()`** 否则 Parquet 损坏。

## 参考来源

- [2026-12-25 官方文档与 rollout 源码复核](../../sources/sites/lerobot-official-docs-20261225.md)

- [LeRobot 仓库归档](../../sources/repos/lerobot.md) — GitHub 主仓、`lerobot-eval`、策略族与硬件
- [LeRobot Hugging Face 组织页归档](../../sources/sites/lerobot-huggingface-org.md) — Hub 资产规模、代表性模型与 Spaces
- [LeRobot EnvHub 官方文档归档](../../sources/sites/lerobot-envhub-docs.md) — `make_env` 契约、URL 格式、安全与多任务返回
- [LeRobotDataset v3.0 官方文档归档](../../sources/sites/lerobot-dataset-v3-docs.md) — Parquet/MP4/meta、流式训练、迁移与 finalize
- [NVIDIA SO-101 Sim2Real 课程](../../sources/courses/nvidia_sim_to_real_so101_isaac.md) — `lerobot-record` 采集 so101_follower/leader 真机与仿真演示
- [Xbotics-Embodied-Guide](../../sources/repos/xbotics-embodied-guide.md)
- [RIO 仓库与论文归档](../../sources/repos/robot-io-rio.md) — 与 LeRobot 数据导出衔接的跨形态实时 I/O 框架
- [FluxVLA Engine 论文归档](../../sources/papers/fluxvla_arxiv_2609_17210.md) — 配置驱动 VLA 工程平台，与 LeRobot 的数据格式与生态互操作对照
- [Cyclo Intelligence 仓库归档](../../sources/repos/cyclo_intelligence.md) — LeRobot 作为 Cyclo 推理后端之一
- [Evo-1 论文与仓库归档](../../sources/papers/evo1_arxiv_2511_04555.md) — 官方 LeRobot 内置轻量 VLA 策略（SO100/SO101）
- [reBot-DevArm 仓库归档](../../sources/repos/rebot-devarm.md) — Seeed 开源桌面臂官方 LeRobot 教程对接
- [carm-lerobot 仓库归档](../../sources/repos/carm_lerobot.md) — 视源 CARM A3/D3 LeRobot 改版与 SDK 交叉
- [ROS2SmolVLA Docker 仓库归档](../../sources/repos/ros2smolvla_docker.md) — `lerobot-record` / `lerobot-train` 接 UR 真机的示例命令
- [Model Hardware Standard 公告归档](../../sources/sites/anthropic-model-hardware-standard.md) — LeRobot 被列为早期 MHS 采用方（研究预览）
- [LeHome / Learning to Fold](../../sources/repos/lehome_solution.md) — SO-ARM101 竞赛全链路与 `lehome_sim` / `lehome_real` 权重
- [LeRobot GitHub Repository](https://github.com/huggingface/lerobot)
- [LeRobot on Hugging Face Hub](https://huggingface.co/lerobot)

- [LingYu Real-World Robotics Dataset](./lingyu-realworld-robotics-dataset.md)：TA2 双臂 VR 遥操作数据，LeRobot v2.1。

## 继续阅读

- 官方文档：<https://huggingface.co/docs/lerobot/index>；ICLR 2026 论文 [arXiv:2602.22818](https://arxiv.org/abs/2602.22818)
- Robot Learning Tutorial 与 [模仿学习](../methods/imitation-learning.md)、[VLA](../methods/vla.md)

## 关联页面

- [Other hand](./other-hand.md)：LeRobot v2/v3 相机标签物理一致性审计工具。

- [SmolVLA](./paper-smolvla.md) / [官方基座模型归档](../../sources/models/smolvla-base.md)：固定 checkpoint 与当前代码输入输出、归一化约定及部署版本边界。

- [Linker LeRobot](./linker-lerobot.md)：面向机械臂与灵巧手的下游采集、训练、部署集成。

- [Xbotics 具身智能教程（21 讲）](./xbotics-embodied-ai-handbook.md) — 以 LeRobot 为主线的中文实践课（采集 / ACT / SmolVLA 微调 / 真机部署）
- [LeRobot EnvHub](../concepts/lerobot-envhub.md) — Hub 仿真环境的加载契约与安全注意
- [LeRobotDataset v3.0](../concepts/lerobot-dataset-v3.md) — 数据集目录布局、流式与 v2.1 迁移
- [HDF5 vs MCAP vs LeRobot](../comparisons/hdf5-mcap-lerobot-data-formats.md) — 采数/日志/训练格式三角
- [VLA](../methods/vla.md) — LeRobot 内置的 π0、SmolVLA 等所属方法族
- [模仿学习](../methods/imitation-learning.md) — ACT、Diffusion Policy 等策略的方法背景
- [Isaac Lab-Arena](./isaac-lab-arena.md)
- [LW BENCHHUB TOUR](./lw-benchhub-tour.md)

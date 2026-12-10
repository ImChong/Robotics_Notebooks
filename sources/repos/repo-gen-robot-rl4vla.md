# gen-robot/RL4VLA：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/gen-robot/RL4VLA
- **入库日期：** 2026-12-10
- **核对范围：** `README.md`、`LICENSE`、`SimplerEnv/simpler_env/train_ms3_ppo.py`、`SimplerEnv/simpler_env/eval_ms3_collect.py`、`SimplerEnv/simpler_env/policies/openvla/openvla_train.py`、`SimplerEnv/simpler_env/env/simpler_wrapper.py` 与 `openvla/vla-scripts/train.py`。
- **通读：** 已完成
- **核对的提交：** `de46e0174e7ac310255a2836718fcefab28b8963`
- **README：** https://github.com/gen-robot/RL4VLA/blob/de46e0174e7ac310255a2836718fcefab28b8963/README.md
- **文档段落：** 入门指引、训练说明
- **核对结论：** 该仓库为论文 *What Can RL Bring to VLA Generalization? An Empirical Study*（arXiv:2505.19789，项目名 VLA-RL-Study）的官方实验代码库，在统一仓内整合了定制版 `openvla/`、`ManiSkill/` 与 `SimplerEnv/` 三个可编辑安装包，对比研究强化学习后训练（PPO / GRPO）与监督微调（SFT）对 OpenVLA 泛化能力的影响。核心 RL 训练入口 `SimplerEnv/simpler_env/train_ms3_ppo.py` 通过 `Runner` 串联 `OpenVLAPolicy`（基于 `OpenVLAForActionPredictionWithValueHead` 挂载 PEFT LoRA 与独立 Value Head）、`OpenVLAPPO`（支持 `ppo` 与 `grpo` 更新）及 `SimlerWrapper`（基于 ManiSkill3 GPU 并行仿真，以 5 Hz 控制频率执行 7-DoF 末端增量位姿与夹爪二值动作，并用阶段性抓取/成功增量塑造奖励）；SFT 对比管线则经由 `eval_ms3_collect.py` 或 ManiSkill 运动规划采集轨迹、转换 RLDS 后调用 `openvla/vla-scripts/finetune.py`。根仓库声明 MIT 许可（Copyright 2024 simpler-env），但实际运行依赖单独安装 PyTorch 2.2 + FlashAttention 2.7.4、RLDS 环境及外部 HuggingFace 预训练检查点。
- [README.md](https://github.com/gen-robot/RL4VLA/blob/de46e0174e7ac310255a2836718fcefab28b8963/README.md)
- [SimplerEnv/simpler_env/train_ms3_ppo.py](https://github.com/gen-robot/RL4VLA/blob/de46e0174e7ac310255a2836718fcefab28b8963/SimplerEnv/simpler_env/train_ms3_ppo.py)
- [SimplerEnv/simpler_env/policies/openvla/openvla_train.py](https://github.com/gen-robot/RL4VLA/blob/de46e0174e7ac310255a2836718fcefab28b8963/SimplerEnv/simpler_env/policies/openvla/openvla_train.py)
- [SimplerEnv/simpler_env/env/simpler_wrapper.py](https://github.com/gen-robot/RL4VLA/blob/de46e0174e7ac310255a2836718fcefab28b8963/SimplerEnv/simpler_env/env/simpler_wrapper.py)

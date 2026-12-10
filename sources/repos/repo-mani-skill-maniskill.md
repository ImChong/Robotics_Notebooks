# mani-skill/ManiSkill：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/mani-skill/ManiSkill
- **入库日期：** 2026-12-10
- **核对范围：** 在提交 `62ff3a58` 核对 `README.md`、`LICENSE`、`LICENSE-3RD-PARTY`、`pyproject.toml`、`setup.py`、`mani_skill/__init__.py`、`mani_skill/envs/sapien_env.py`、`mani_skill/examples/demo_random_action.py` 与 `examples/baselines/act/train.py`
- **通读：** 已完成
- **核对的提交：** `62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3`
- **README：** https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/README.md
- **维护方短描述：** Manipulation Skill Framework, an open source GPU parallelized robotics simulator and benchmark
- **文档段落：** 入门指引、引用信息
- **核对结论：** 该仓库（ManiSkill 3，PyPI 包 `mani_skill` 版本 `3.0.1`，对应 RSS 2025 论文）是基于 SAPIEN 3 与 PhysX 的开源 GPU 并行机器人仿真与操作技能基准测试框架，同时支持同构与异构多环境并行仿真、高吞吐视觉数据采集、Real2Sim 评估及 Sim2Real 基线。核心环境基类 `BaseEnv`（`mani_skill/envs/sapien_env.py`）继承 `gymnasium.Env`，统一封装 `sim_backend`（`auto` / `physx_cpu` / `physx_cuda`）、`render_backend`、`obs_mode`、`control_mode` 与 `BatchedRNG`，通过 `gym.make` 创建并由 `demo_random_action.py` 或 `examples/baselines/`（ACT、Diffusion Policy、RFCL、RLPD、TD-MPC2 等）驱动训练与评测。系统要求 Python `>=3.9`、PyTorch、Vulkan 渲染环境与 `sapien>=3.0.x`；注意代码按 Apache-2.0（部分三方为 BSD）开源，但场景与物体资产遵循 `CC BY-NC 4.0` 非商业许可。
- [README.md](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/README.md)
- [setup.py](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/setup.py)
- [mani_skill/envs/sapien_env.py](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/sapien_env.py)
- [mani_skill/examples/demo_random_action.py](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/examples/demo_random_action.py)

# project-instinct/InstinctLab：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/project-instinct/InstinctLab
- **入库日期：** 2026-12-10
- **核对范围：** 在提交 `de6b92f0` 核对 `README.md`、`LICENSE`、`CONTRIBUTOR_AGREEMENT.md`、`pyproject.toml`、`source/instinctlab/setup.py`、`scripts/instinct_rl/cli_args.py`、`scripts/instinct_rl/train.py`、`scripts/GMR_to_instinct.py` 与 `scripts/amass_filter.py`
- **通读：** 已完成
- **核对的提交：** `de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057`
- **README：** https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/README.md
- **核对结论：** 该仓库是 Project Instinct 生态中的仿真与强化学习训练环境侧（与外部仓库 `instinct_rl` 和真机部署侧 `instinct_onboard` 配套），基于 Isaac Sim 5.1.0 与 Isaac Lab 2.3.2（指定提交 `f73c331738`）及 Python 3.11 构建，面向人形与足式机器人的全身控制任务。核心 Python 包 `instinctlab` 位于 `source/instinctlab/`，通过 `gym.register` 注册 `instinctlab.envs:InstinctRlEnv` 环境；训练入口 `scripts/instinct_rl/train.py` 启动 `AppLauncher`、通过 `@hydra_task_config` 加载任务与智能体配置，经 `InstinctRlVecEnvWrapper` 封装后调用 `instinct_rl.runners.OnPolicyRunner.learn` 执行训练（支持多卡 NCCL 分布式、断点恢复与 `cProfile`），`play.py` 支持导出 ONNX 策略，另有 `scripts/GMR_to_instinct.py` 与 `scripts/amass_filter.py` 用于动作重定向格式转换与过滤。项目 `README.md`、`LICENSE` 与 `CONTRIBUTOR_AGREEMENT.md` 均声明采用非商业的 `CC BY-NC 4.0` 协议（并继承 IsaacLab 许可），而 `source/instinctlab/setup.py` 元数据中 `license` 字段标为 `"MIT"`。
- [README.md](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/README.md)
- [source/instinctlab/setup.py](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/source/instinctlab/setup.py)
- [scripts/instinct_rl/train.py](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/scripts/instinct_rl/train.py)
- [scripts/GMR_to_instinct.py](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/scripts/GMR_to_instinct.py)

# MCZhi/Driving-IRL-NGSIM：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/MCZhi/Driving-IRL-NGSIM
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `d384749cd66657083c43da47f269d498b77cf988` 下的 `README.md`、`LICENSE`、`requirements.txt`、`dump_data.py`、`general_IRL.py`、`personal_IRL.py`、`NGSIM_env/envs/ngsim_env.py`、`NGSIM_env/data/ngsim.py` 与 `NGSIM_env/vehicle/planner.py`。
- **通读：** 已完成
- **核对的提交：** `d384749cd66657083c43da47f269d498b77cf988`
- **README：** https://github.com/MCZhi/Driving-IRL-NGSIM/blob/d384749cd66657083c43da47f269d498b77cf988/README.md
- **维护方短描述：** \[T-ITS\] Driving Behavior Modeling using Naturalistic Human Driving Data with Inverse Reinforcement Learning
- **文档段落：** 入门指引
- **核对结论：** 该仓库为 IEEE T-ITS 2021 论文 *Driving Behavior Modeling Using Naturalistic Human Driving Data With Inverse Reinforcement Learning* 的官方 MIT 开源实现，结合了基于 `highway-env` 改造的自然驾驶轨迹回放与交互仿真环境 `NGSIM_env` 和最大熵逆强化学习（MaxEnt IRL）训练评估脚本。运行流程分为三步：首先通过 `dump_data.py` 调用 `ngsim_data` 清洗并序列化美国交通部 NGSIM 原始 CSV 轨迹至 `NGSIM_env/data/processed/`；随后运行 `personal_IRL.py`（单车个性化建模）或 `general_IRL.py`（跨 20 辆车通用建模），在 `NGSIMEnv` 中沿横向偏移与目标速度网格采样 5 秒多项式候选轨迹并提取 8 维特征，利用梯度下降迭代更新奖励权重 $\theta$ 并对比人类轨迹计算 `human_likeness` 与测试日志 CSV。

## 已核对的关键文件

- [README.md](https://github.com/MCZhi/Driving-IRL-NGSIM/blob/d384749cd66657083c43da47f269d498b77cf988/README.md)
- [dump_data.py](https://github.com/MCZhi/Driving-IRL-NGSIM/blob/d384749cd66657083c43da47f269d498b77cf988/dump_data.py)
- [personal_IRL.py](https://github.com/MCZhi/Driving-IRL-NGSIM/blob/d384749cd66657083c43da47f269d498b77cf988/personal_IRL.py)
- [general_IRL.py](https://github.com/MCZhi/Driving-IRL-NGSIM/blob/d384749cd66657083c43da47f269d498b77cf988/general_IRL.py)
- [NGSIM_env/envs/ngsim_env.py](https://github.com/MCZhi/Driving-IRL-NGSIM/blob/d384749cd66657083c43da47f269d498b77cf988/NGSIM_env/envs/ngsim_env.py)

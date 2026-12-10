---
type: entity
status: complete
project_id: repo-mczhi-driving-irl-ngsim
updated: '2026-12-10'
tags:
- repo
- github
summary: MCZhi/Driving-IRL-NGSIM 的仓库级技术解析；记录其基于 NGSIM 自然驾驶数据与 highway-env 构建的采样轨迹特征提取及 MaxEnt IRL 驾驶行为建模代码。
code: https://github.com/MCZhi/Driving-IRL-NGSIM
repository_owner: MCZhi
original:
- ../../sources/repos/repo-mczhi-driving-irl-ngsim.md
sources:
- ../../sources/repos/repo-mczhi-driving-irl-ngsim.md
related:
- ../methods/trajectory-optimization.md
- ../methods/model-predictive-control.md
---

# Driving-IRL-NGSIM 仓库详情 | MCZhi/Driving-IRL-NGSIM

## 一句话定义

`MCZhi/Driving-IRL-NGSIM` 是 IEEE T-ITS 2021 自然人类驾驶行为建模论文的 MIT 开源实现，提供基于 NGSIM 数据集的交互式 Gym 仿真环境 `NGSIMEnv` 与个性化/通用最大熵逆强化学习（IRL）训练脚本。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| IRL | Inverse Reinforcement Learning | 逆强化学习，用于从真实人类驾驶轨迹反推线性奖励权重 $\theta$ |
| NGSIM | Next Generation Simulation | 美国交通部公开的 US-101/I-80 真实高速公路车辆轨迹数据集 |
| IDM | Intelligent Driver Model | `NGSIMEnv` 中控制周围背景车与主车可选交互模式的跟驰模型参数开关 |
| CSV | Comma-Separated Values | 原始 NGSIM 数据输入格式与 IRL 训练/测试日志输出格式 |

## 为什么重要

在自动驾驶决策规划中，人工调参设计的代价函数往往难以匹配不同人类驾驶员在高速变道与跟驰中的真实偏好。该仓库基于 `highway-env` 与 `NGSIM-interface` 打造了一套轻量级 Python 基准：将连续驾驶行为离散为“横向偏移 × 目标车速”候选轨迹集合，直接提取 8 维运动学与安全特征，实现了从真实人类轨迹学习个性化（`personal_IRL.py`）和群体通用（`general_IRL.py`）奖励函数的完整可复现实验流。

## 核心机制与资料入口

核对 `README.md`、`dump_data.py`、`personal_IRL.py`、`general_IRL.py` 与 `NGSIM_env/`，代码工作流由三层组成：

1. **NGSIM 数据预处理（`dump_data.py` & `NGSIM_env/data/ngsim.py`）**：读取官方导出的 NGSIM CSV，经 `ngsim_data(scene).read_from_csv()` 与 `clean()` 清洗后，序列化存盘到 `NGSIM_env/data/processed/<scene>` 目录供快速回放。
2. **交互式轨迹回放与特征提取环境（`NGSIM_env/envs/ngsim_env.py` & `NGSIM_env/vehicle/planner.py`）**：`NGSIMEnv` 继承自 Gym 环境，支持以 `human=True` 回放目标车辆真实轨迹，或传入动作 `(lateral, target_speed, 5)` 结合多项式轨迹规划器生成 5 秒候选轨迹，并返回归一化前的 8 维轨迹特征 `features[:-1]` 与与人类轨迹的接近度指标 `human_likeness = features[-1]`。
3. **个性化与通用 IRL 训练（`personal_IRL.py` & `general_IRL.py`）**：`personal_IRL.py` 针对单辆目标车（默认 `vehicle_id = 317`，US-101）抽取 35 个训练时间窗与 15 个测试时间窗；`general_IRL.py` 遍历 20 辆车（每车 10 个时间窗）。两脚本均对所有候选轨迹和人类轨迹特征做最大值归一化，通过最大熵分布 `exp(dot(features, theta))` 计算期望特征差与 L2 正则项（`lr = 0.05`、`lam = 0.01`、`n_iters = 200`）更新奖励权重 $\theta$，最后在测试窗口上输出类人度与概率对数似然。

### 项目流程

```mermaid
flowchart LR
    A["NGSIM 原始 CSV 数据"] --> B["dump_data.py 清洗并转存 processed/<scene>"]
    B --> C["NGSIMEnv(scene='us-101') 场景回放与采样"]
    C --> D["遍历 lateral_offsets × target_speeds 采样候选轨迹"]
    C --> E["env.reset(human=True) 提取人类真值轨迹特征"]
    D --> F["特征归一化 + MaxEnt IRL 梯度更新权重 theta"]
    E --> F
    F --> G["测试集计算 human_likeness 并写入 CSV 日志"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Prep as "dump_data.py"
    participant Script as "personal_IRL.py / general_IRL.py"
    participant Env as "NGSIMEnv (ngsim_env.py)"
    participant Log as "CSV Log (training / testing_log)"

    Prep->>Prep: ngsim_data(scene).read_from_csv() -> clean() -> dump()
    Script->>Env: NGSIMEnv(scene='us-101', period=0, vehicle_id=...)
    loop 遍历 train_steps 时间窗
        Script->>Env: reset(reset_time=start) 与 sampling_space()
        loop 遍历 lateral_offsets x target_speeds
            Script->>Env: step((lateral, target_speed, 5))
            Env-->>Script: 返回 traj_features (8维) 与 human_likeness
        end
        Script->>Env: reset(reset_time=start, human=True) -> step()
        Env-->>Script: 返回人类示教特征 human_traj_features
    end
    Script->>Script: 200 轮梯度更新 theta (特征期望匹配 + L2 正则)
    Script->>Log: 写入 training_log / testing_log CSV
```

图依据：`dump_data.py`、`personal_IRL.py`、`general_IRL.py` 与 `NGSIM_env/envs/ngsim_env.py`。

## 工程实践

- **Python 依赖版本**：`requirements.txt` 固定了较早期的生态版本，包括 `gym==0.18.3`、`numpy==1.21.1`、`pandas==1.3.0`、`pygame==2.0.0` 与 `scipy==1.7.0`，在新版本 Python/NumPy/Gymnasium 环境下需单独建立虚拟环境复现。
- **数据集获取与采样随机性**：仓库不包含 NGSIM 原始数据文件，需先从美国交通部网站导出 CSV 后执行 `dump_data.py`；此外 `personal_IRL.py` 与 `general_IRL.py` 中使用 `np.random.choice(..., replace=False)` 划分训练/测试时间步且未在脚本顶部固定随机种子，并需区分离线轨迹重放验证与闭环交互验证（`IDM=False` vs `True`）的指标口径。

## 局限

- 本页是对固定提交 `d384749` 的静态源码与文档核对，未下载 NGSIM CSV 原始数据集，也未在本地配置 `gym==0.18.3` 环境运行训练与测试脚本。
- 仓库以 `MIT` 协议开源（并声明融合了同样基于 MIT 协议的 `NGSIM-interface` 与 `highway-env`），但使用时须遵守外部 NGSIM 数据集自身的使用条款。

## 关联页面

- [trajectory-optimization](../methods/trajectory-optimization.md)
- [model-predictive-control](../methods/model-predictive-control.md)

## 参考来源

- [上游 GitHub](https://github.com/MCZhi/Driving-IRL-NGSIM)
- [核对的 README](https://github.com/MCZhi/Driving-IRL-NGSIM/blob/d384749cd66657083c43da47f269d498b77cf988/README.md)
- [dump_data.py](https://github.com/MCZhi/Driving-IRL-NGSIM/blob/d384749cd66657083c43da47f269d498b77cf988/dump_data.py)
- [personal_IRL.py](https://github.com/MCZhi/Driving-IRL-NGSIM/blob/d384749cd66657083c43da47f269d498b77cf988/personal_IRL.py)
- [general_IRL.py](https://github.com/MCZhi/Driving-IRL-NGSIM/blob/d384749cd66657083c43da47f269d498b77cf988/general_IRL.py)
- [档案与版本信息](../../sources/repos/repo-mczhi-driving-irl-ngsim.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)

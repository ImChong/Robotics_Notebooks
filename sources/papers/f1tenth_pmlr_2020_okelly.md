# F1TENTH: An Open-source Evaluation Environment for Continuous Control and Reinforcement Learning（PMLR 2020）

> 论文来源归档（ingest）

- **标题：** F1TENTH: An Open-source Evaluation Environment for Continuous Control and Reinforcement Learning
- **缩写：** F1TENTH（NeurIPS 2019 Benchmark & Simulation）
- **类型：** paper / autonomous-car-racing / simulator / f1tenth / sim2real / multi-agent
- **作者：** Matthew O'Kelly、Hongrui Zheng、Dhruv Karthik、Rahul Mangharam
- **机构：** 宾夕法尼亚大学（UPenn）
- **期刊/会议：** *Proceedings of Machine Learning Research (PMLR)*，Vol. 123, pp. 77–89，2020（NeurIPS 2019 Competition & Demo Track）
- **PDF：** <http://proceedings.mlr.press/v123/o-kelly20a/o-kelly20a.pdf>
- **代码：** <https://github.com/f1tenth/f1tenth_gym>（**已开源**，MIT；归档见 [`sources/repos/f1tenth_gym.md`](../repos/f1tenth_gym.md)）
- **核对范围：** 全文通读（§1–§5：1/10 实车硬件、ROS SIL 与 Gym 训练双模、CommonRoad 单轨滑移动力学、TunerCar CMA-ES 参数辨识 0.61% sim-real 圈速差距及多车动态博弈）及官方仓 `gym/f110_gym/envs/f110_env.py` / `dynamic_models.py`
- **通读：** 已完成
- **入库日期：** 2026-11-30
- **一句话说明：** 确立 1/10 自主竞速开源硬件–仿真一体化标准 **F1TENTH Gym**：内置与 CommonRoad 对齐的单轨滑移非线性动力学和 2D LiDAR 光线追踪，在实车物理参数辨识后实现仅 **0.61%** 的真机单圈 Sim2Real 差距。

---

## 核心摘录（来自论文全文与源码）

### 1. 软硬一致双模式仿真栈（§2–§3）

- **1/10 标准化车体：** 基于 Traxxas 底盘 + VESC 电调 + Hokuyo 40 Hz 2D 激光雷达 + NVIDIA Jetson TX2/Orin，车长约 `0.58 m`、轴宽 `0.31 m`、总重 `3.74 kg`（见 `f110_env.py` 默认 `params`）。
- **单轨动力学（Single-Track Drift-Capable Model）：** 继承 TUM CommonRoad 车辆模型（`dynamic_models.py`），包含前后轴角刚度 \((C_{Sf}, C_{Sr})\)、切换临界车速 `v_switch`（区分电机轮打滑功率受限与纯加减速上限）、转向角速度上限与横向滑移状态 \(\beta, r\)，能反映真实转向不足与轻微过度转向滑移边界，而非理想纯运动学自行车。
- **双模式架构：** 既支持无头（headless）Numba-JIT 加速 Gym RL 高速训练，又无缝对接 ROS 节点栈做多车对抗（head-to-head dynamic games）。

### 2. TunerCar 系统辨识与 Sim2Real 验证（§4）

- 利用 **CMA-ES** 无导数进化优化器拟合摩擦系数 \(\mu\)、轮胎侧偏刚度及传感器延迟参数（TunerCar），实测最优纯跟踪/MPC 轨迹在真实室内赛道圈速与 F1TENTH 仿真之间仅存在 **0.61%** 平均相对误差；同时提供安全屏障 DAgger（SSIL）与多车超车避撞 benchmark。

## 对 wiki 的映射

- 实体页：[F1TENTH Gym](../../wiki/entities/f1tenth-gym.md)
- 任务页：[自主赛车竞速](../../wiki/tasks/autonomous-car-racing.md)
- 纵深路线：[AI 竞速赛车纵深路线](../../roadmap/depth-car-racing.md) Stage 6

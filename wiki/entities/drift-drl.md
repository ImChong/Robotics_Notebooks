---
type: entity
tags: [entity, autonomous-driving, drift, reinforcement-learning, carla, paper]
status: complete
updated: 2026-11-30
arxiv: "2001.01377"
code: https://github.com/caipeide/drift_drl
related:
  - ../tasks/autonomous-car-racing.md
  - ../concepts/autonomous-drifting-control.md
  - ../comparisons/grip-racing-vs-drifting-control.md
  - ../overview/racing-drift-rl-open-source-landscape.md
  - ./carla.md
  - ./xcar-rlgpu.md
  - ../methods/sac.md
  - ../methods/reinforcement-learning.md
  - ../concepts/sim2real.md
  - ../../roadmap/depth-car-racing.md
sources:
  - ../../sources/repos/drift_drl.md
  - ../../sources/papers/cai_2020_drift_drl.md
  - ../../sources/sites/drift_drl_google_sites.md
  - ../../sources/papers/racing_drift_rl_open_source_landscape.md
original:
  - ../../sources/papers/cai_2020_drift_drl.md
  - ../../sources/repos/drift_drl.md
summary: "ICRA 2020 经典工作：CARLA 定制仿真上深度 RL 实现高速自主漂移；七地图分阶段训练，开源代码需配合作者 CARLA 0.9.5 build。"
---

# drift_drl（High-speed Autonomous Drifting with DRL）

**drift_drl** 是 Cai 等提出的 **高速自主漂移深度强化学习** 方法与官方实现（*IEEE RA-L & ICRA 2020*），在 **CARLA 0.9.5 定制仿真** 上训练侧滑稳定的高速过弯策略。

## 一句话定义

> 在 RL 漂移文献里，drift_drl 是 **CARLA 系早期标杆**：用分阶段参考轨迹与定制低层车辆模型，把「高速漂移过弯」做成可复现的 DRL 基准——但复现门槛在 **非主线 CARLA 版本**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DRL | Deep Reinforcement Learning | 深度强化学习 |
| CARLA | Car Learning to Act | 仿真宿主 |
| ICRA | IEEE International Conference on Robotics and Automation | 2020 发表会议 |
| RA-L | IEEE Robotics and Automation Letters | 同期期刊 |

## 为什么重要

1. **问题定义清晰**：七张地图 + 公开参考轨迹 `code/ref_trajectory`，便于对照后续工作（如 [DOA](https://github.com/ustcly/DOA)）。
2. **CARLA 漂移范式先驱**：影响后续 CARLA 0.9.14 障碍漂移等研究。
3. **项目页与代码齐全**：[Google Sites](https://sites.google.com/view/autonomous-drifting-with-drl) 链到 GitHub（**已开源 MIT**）。

## 核心原理

- **42 维误差 + 向量场前瞻状态表达：** 摒弃全局世界坐标，将当前横向追踪误差 `cte`、向量场导向角偏差（VFG）`hea`、车身侧偏角 \(\beta\)、横摆角速度及前方多步赛道曲率点编码为 42 维局部相对观测（ICRA 2020 论文消融证明相对 30 维简化版本大幅降低急弯出界方差）。
- **SAC 训练与非对称动作平滑滤波：** 在 `code/train_sac.py` + `code/SACAgent.py` 架构中对输出动作施加低通平滑滤波矩阵 \(\mathbf{K}_1 = \operatorname{diag}(0.1, 0.3),\; \mathbf{K}_2 = \operatorname{diag}(0.9, 0.7)\)，大幅抑制油门/前轮反打振荡；同时提供无专家目标侧偏角参考的自发漂移变体 **SAC-APP**（`code/environment_app.py` / `code/test_sac_app.py`）。
- **核心泛化实测指标：** 在 6 张曲线图训练后，于未见测试图 (g) 上 Audi A2 最高速度达 **103.71 km/h**、侧偏角 **29.23°**；零样本迁移至未见车型（BMW GrandTourer、Jeep 等）与未知路面摩擦，稳定漂移最高达到 **128.07 km/h**、**45.03°** 侧偏角。
- **环境与源码栈：** `conda env create -f environment_drift.yaml` + CARLA 0.9.5 定制 build；`traj_0` 至 `traj_6` 控制地图 (a–g) 分阶段课程与泛化测试；详见 [arXiv:2001.01377](https://arxiv.org/abs/2001.01377)。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Train as code/ 训练脚本
    participant Agent as DRL 策略网络
    participant Bridge as CARLA Python API
    participant Sim as CARLA 0.9.5 定制仿真

    Train->>Sim: 启动 CarlaUE4（定制 build）
    loop 回合
        Train->>Bridge: reset / spawn ego
        Bridge->>Sim: 同步 tick
        loop 控制步
            Train->>Agent: 观测 → 动作
            Agent-->>Train: 转向/油门
            Train->>Bridge: apply_control
            Bridge->>Sim: 车辆动力学 + 侧滑
            Sim-->>Bridge: 传感器/状态
            Bridge-->>Train: reward 计算
        end
    end
```

复现关键：先按 README 配置定制 CARLA 路径环境变量，再进入 `code/` 训练。

## 工程实践

| 项 | 说明 |
|----|------|
| 开源状态 | **已开源**（GitHub + 项目页）；仿真包单独下载 |
| GPU | README 测试 GTX 1080Ti |
| OS | Ubuntu 16.04 / 20.04 |

## 常见误区或局限

- **误区：任意 CARLA 版本可跑** — 需作者 **0.9.5 定制 build**；与 [DOA](https://github.com/ustcly/DOA) 的 0.9.14 **不通用**。
- **局限：** 仓库 2021 年后较少更新；新项目更常看 f1tenth_gym 或 xcar-rlgpu 轻量栈。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，理解策略训练的优化目标。
- [CARLA](./carla.md)
- [赛车漂移 RL 开源景观](../overview/racing-drift-rl-open-source-landscape.md)
- [强化学习](../methods/reinforcement-learning.md)

## 参考来源

- [sources/repos/drift_drl.md](../../sources/repos/drift_drl.md)
- [sources/sites/drift_drl_google_sites.md](../../sources/sites/drift_drl_google_sites.md)

## 推荐继续阅读

- [论文 PDF](https://arxiv.org/abs/2001.01377)
- [DOA 仓库](https://github.com/ustcly/DOA) — CARLA 0.9.14 障碍漂移后继

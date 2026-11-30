# High-Speed Autonomous Drifting with Deep Reinforcement Learning（ICRA 2020 / drift_drl）

> 论文来源归档（ingest）

- **标题：** High-Speed Autonomous Drifting with Deep Reinforcement Learning
- **缩写：** drift_drl
- **类型：** paper / autonomous-drifting / sac / reinforcement-learning / carla
- **作者：** Peide Cai、Xiaodong Mei、Lei Tai、Yuxiang Sun、Ming Liu
- **机构：** 香港科技大学（HKUST）、Alibaba A.I. Labs
- **会议：** *IEEE International Conference on Robotics and Automation (ICRA)*，2020（arXiv:2001.01377v1）
- **arXiv：** <https://arxiv.org/abs/2001.01377>
- **PDF：** <https://arxiv.org/pdf/2001.01377v1>
- **项目页：** <https://sites.google.com/view/autonomous-drifting-with-drl> — 归档见 [`sources/sites/drift_drl_google_sites.md`](../sites/drift_drl_google_sites.md)
- **代码：** <https://github.com/caipeide/drift_drl>（**已开源**，MIT；需自行获取 CARLA 0.9.5 build；归档见 [`sources/repos/drift_drl.md`](../repos/drift_drl.md)）
- **核对范围：** 全文通读（§I–§V：基于误差的 42 维状态、向量场导向与动作平滑滤波、CARLA 0.9.5 6+1 地图训练与跨车型/跨摩擦/SAC-APP 无专家滑移参考消融）及官方仓 `code/train_sac.py` / `code/environment.py`
- **通读：** 已完成
- **入库日期：** 2026-11-30
- **一句话说明：** 基于 **SAC** 与相对误差 + 多步前瞻的 **42 维状态表达**，无需离线精确车辆参数模型，在 CARLA 中实现高达 `128 km/h`、`45°` 侧偏角的高速自主漂移，并展示对未知路面摩擦系数与未见车型的零样本泛化能力。

---

## 核心摘录（来自论文全文与源码）

### 1. 为什么常规绝对位姿输入难以泛化到不同曲率弯道？

- **状态重构（42-D 错误 + 前瞻表达）：** 不使用全局 \((x, y, \psi)\)，而构建轨迹相对误差（横向偏差 `cte`、向量场导向角偏差 VFG `hea`）、当前速度/横摆率/侧偏角 \(\beta\) 以及前方多步曲率参考，并在输出动作执行层施加强非对称平滑低通滤波：
  \[
  \mathbf{K}_1 = \operatorname{diag}(0.1, 0.3),\quad \mathbf{K}_2 = \operatorname{diag}(0.9, 0.7)
  \]
  分别平抑油门与前轮转角的高频策略抖动，显著加速 SAC 收敛且避免打滑失控。
- **SAC-42 vs SAC-30 消融：** 消融证明完整 42 维历史+前瞻几何特征比简化 30 维在急弯高速切入段的轨迹跟踪方差更小、冲出边界率明显下降。

### 2. 无模型泛化与无专家参照漂移（SAC-APP）

- **跨地图评测：** 在 6 张曲线地图（a–f）顺序训练，在完全未见过的复合急弯测试图（g）上 **Audi A2** 最高速度达到 **`103.71 km/h`**、侧偏角达 **`29.23 deg`**。
- **未知质量/摩擦/车型零样本泛化：** 直接迁移至未参与训练的 **BMW GrandTourer、Jeep、Mercedes** 等不同质量/轴距车辆与多档摩擦表面，最高稳定过弯速度 **`128.07 km/h`**、极限侧偏角 **`45.03 deg`**。
- **SAC-APP（不依赖专家目标侧偏角）：** 当不人为预设专家 \(\beta_{\text{ref}}\)，仅奖励沿弯心向量场推进与切线高速通行时，SAC-APP 在低摩擦急弯会自动涌现“先甩尾反打再加速出弯”的自发漂移行为（`code/environment_app.py` / `code/test_sac_app.py`）。

## 对 wiki 的映射

- 实体页：[drift_drl](../../wiki/entities/drift-drl.md)
- 概念页：[自主漂移控制](../../wiki/concepts/autonomous-drifting-control.md)
- 对比页：[抓地竞速 vs 漂移控制](../../wiki/comparisons/grip-racing-vs-drifting-control.md)
- 纵深路线：[AI 竞速赛车纵深路线](../../roadmap/depth-car-racing.md) Stage 4

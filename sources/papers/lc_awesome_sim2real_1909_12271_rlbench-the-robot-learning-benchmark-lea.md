# RLBench: The Robot Learning Benchmark & Learning Environment

> 来源归档（LongchaoDa AwesomeSim2Real 策展索引级）

- **列表：** [AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real)
- **分组：** Robotics Benchmarks
- **编号：** 088/139
- **入库日期：** 2026-09-18
- **arXiv：** 1909.12271
- **出处：** IEEE Robotics and Automation Letters (RA-L) 2020
- **论文：** <https://arxiv.org/abs/1909.12271>
- **代码：** <https://github.com/stepjam/RLBench>
- **通读：** 已完成
- **核对范围：** 2026-12-25 复读 arXiv:1909.12271v1 8 页 §I–VII、Fig.1–7、参考文献；并核对当前 master 的 task_environment.py（blob bb24253e8489411d35c24ca27039ade0113513ad）及 imitation_learning.py（blob 4b7675c503383f14fd3a657ba3205030ebd2a3a2），未运行仿真。此前 2026-11-21 核对 `stepjam/RLBench@02720bb` `README.md`、`rlbench/environment.py`、`examples/imitation_learning.py`
- **Highlights（清单）：** 基于 V-REP / CoppeliaSim + PyRep 的 7-DoF Franka Panda 视觉操作基准：100 个独特任务（含多变体）与 OMPL 运动规划器生成无限示范（RGB/深度/分割掩码，肩部双目 + 腕部单目相机），配套 `FS10/25/50/95_V1` Few-Shot 挑战与可替换机械臂接口。
- **沉淀到 wiki：** [`wiki/entities/rlbench.md`](../../wiki/entities/rlbench.md)

---

## 论文与源码口径
原文 §V 预留 100 任务中的 10% 做 meta-test，即 10 个未见任务；当前仓 README 的 FS10/25/50/95_V1 是后续协议，每组 5 个测试任务，二者不能混作同一次评测。原文 §IV 的 sparse +1 为任务成功奖励；当前 TaskEnvironment.step 还允许 shaped_rewards 且要求 task.reward() 实现。get_demos(live_demos=True) 会重置、调用 Scene.get_demo 并有限次数重试；离线模式要求 dataset_root。Fig.7 对75任务各五条示范显示约100–1000步长。样例 imitation_learning 的 predict_action 为随机7维，behaviour_cloning_loss 固定1，不是完成的行为克隆训练器。

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/rlbench.md`](../../wiki/entities/rlbench.md)
- 列表实体：[`wiki/entities/awesome-sim2real.md`](../../wiki/entities/awesome-sim2real.md)

# Haarnoja SAC 原始实现核对

- **仓库：** https://github.com/haarnoja/sac
- **核对日期：** 2026-12-25
- **核对范围：** 作者 README，`examples/mujoco_all_sac.py`（blob 83afb81da03e872b45abf418c954a400638268c5），`sac/algos/sac.py` 的训练、critic、actor、target update 核心函数。原版独立 V，state value target 由双 Q min 与 log_pi 得到，重参数化 actor loss 使用 Q1。无训练或仿真复现。
- **通读：** 已完成
- **源论文：** [SAC](../papers/sac_reading_arxiv_1801_01290.md)
- **对应节点：** [SAC 论文](../../wiki/entities/paper-soft-actor-critic.md)

该仓 README 标明不再维护、建议新 softlearning；这不改变论文原始身份。不得将续作的温度自动调节混作 ICML 2018 原公式。

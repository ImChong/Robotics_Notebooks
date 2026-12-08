# SimPT: An Automated Simulation Framework for Intervention-Based VLA Post-Training

- **类型：** 论文原文
- **原文：** <https://arxiv.org/html/2610.29161v1>
- **通读：** 已完成
- **核对范围：** 正文 §§I–V、过程图、恢复与后训练评测表、真机电缆插入对照。

## 原文核对

进度图用仿真特权状态判定阶段并保存稳定快照，失败后 CuRobo 专家从较晚的阶段尝试恢复，失败则回退到较早阶段。7 项 RoboTwin 任务的恢复尝试 3781→945，恢复率 93.4%→98.9%，不等于总策略成功率。RECAP-CF-LPF 以交叉拟合价值预测加低通滤波，留出仿真成功率 76.50%→79.36%；另在真机人工干预后训练的 25 个以太网插入场景报告 18/25→24/25。

对应[知识页](../../wiki/entities/paper-simpt-intervention-based-vla-post-training.md)。

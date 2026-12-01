# PDM: Improved Adversarial Imitation Learning for Legged Robots via Parallel-Policy Distribution Matching

> 一手论文归档（arXiv:2611.37622 v1）

- **类型：** 论文 / arXiv 预印本
- **原文：** [arXiv:2611.37622](https://arxiv.org/abs/2611.37622) / [v1 PDF](https://arxiv.org/pdf/2611.37622v1)
- **作者：** Jiahui Zhang、Zeren Luo、Yimin Han、Yeke Chen、Shihao Dong、Liu Zhao、Yudong Zhao、Annan Tang、Peng Lu
- **机构：** 香港大学自适应机器人控制实验室（ArcLab）、众擎机器人
- **提交日期：** 2026-11-27
- **入库日期：** 2026-12-01
- **通读：** 已完成
- **核对范围：** v1 正文 §I–VIII、算法 1、表 I–V、图 4–14 与附录 §IX。PDF 与 arXiv 条目未列官方实现；检索完整标题未验证到官方仓库。

## 核心论文摘录

### 1. 双支从头并行（§III、算法 1）

每次环境重置按固定概率分配给参考跟踪专家或下游任务。两支共享机器人动力学和动作空间，观察、奖励和 PPO 更新独立。

- **对 wiki 的映射：** [PDM：用并行策略分布匹配改进足式机器人对抗模仿](../../wiki/entities/paper-pdm-legged-robots.md)

### 2. 判别器监督与随机样本（§III–V）

对齐三步状态历史，用两个缓冲训练单一判别器；下游支使用分布匹配奖励，实验默认专家权重 βE=0，只优化参考跟踪与正则。随机探索加大状态覆盖但过大噪声损害动作保真。

- **对 wiki 的映射：** [PDM：用并行策略分布匹配改进足式机器人对抗模仿](../../wiki/entities/paper-pdm-legged-robots.md)

### 3. 实体部署（§IV D、VI、VII）

采用 IsaacLab、RSL-RL 和域随机化训练；部署只用任务策略、本体感知与任务命令，不附参考动作相位或专家。PM01 23 关节，与仿真的 G1 是不同实验。

- **对 wiki 的映射：** [PDM：用并行策略分布匹配改进足式机器人对抗模仿](../../wiki/entities/paper-pdm-legged-robots.md)

## 开放边界

每任务单独训练判别器，存在行为模式收缩；并行更新的单次迭代约为单策略的 1.5–2 倍。暂未核实官方训练/部署实现、权重或项目页，不能直接复现实验。

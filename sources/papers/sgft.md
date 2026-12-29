# Rapidly Adapting Policies to the Real World via Simulation-Guided Fine-Tuning

- **原文：** https://arxiv.org/abs/2502.02705v1 · [HTML](https://arxiv.org/html/2502.02705v1)
- **机构：** 华盛顿大学（University of Washington）、微软研究院（Microsoft Research）
- **作者：** Patrick Yin、Tyler Westenbroek、Simran Bagaria、Kevin Huang、Ching-an Cheng、Andrey Kolobov、Abhishek Gupta
- **项目主页：** https://weirdlabuw.github.io/sgft/
- **代码：** https://github.com/WEIRDLabUW/sgft
- **核对范围：** 正文 §1–8、附录 A–D（证明、任务、配置与定性分析）、图1–7及表1–3图注文本；未逐篇核验引用文献或逐帧观看演示。2026-12-29。
- **通读：** 已完成

## 原文核对

- 将真实奖励改写为 r+γVsim(s′)−Vsim(s)，有限 H 步累积等价于终端价值加真实短期奖励（初始势函数不随候选动作变化）。与无限时域 PBRS 不同，有限 H 主动引入仿真任务结构偏差。Dyna-SGFT 从真实回放状态短分支生成合成数据，用 SAC 优化；MPC-SGFT 使用学习的真实动力学和仿真价值作为短期在线规划终端。定理需要 Vsim 可改进、价值误差和学习动力学误差有界，短 H 才能得到近优界；价值排序错或动作无法实现有效状态转换时会失效。
- 论文五个 Franka FR3 真机任务包括锤击、桌腿插入、圆盘推动、毛巾和软球推动；5Hz 策略，锤击和推动一小时内达到 100%，插入两小时内达70%（论文学习曲线，非固定新对象泛化）。附录 C先采20条预训练策略真实轨迹，SAC 重置 critic、冻结 Vsim、继续 actor与动力学训练，单真实采样并额外生成5个短分支；实际100%不是所有任务同一数据量下成功。项目页的“<5 min fine-tuning data”与累计壁钟时长不是同口径。
- 官方 MIT 代码只演示 DMC sim-to-sim TD-MPC2；不是论文真实FR3的完整源码，SAC真机版本及具体权重未见发布。代码默认配置 horizon=3；论文 MPC 实验 H=4，不可将配置直接当作复现实验。实际奖励依赖对象姿态或位置，不是从任意原始RGB直接学奖励。

- **对 wiki 的映射：** [实体](../../wiki/entities/paper-sgft.md)

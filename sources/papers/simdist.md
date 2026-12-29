# Simulation Distillation: Pretraining World Models in Simulation for Rapid Real-World Adaptation

- **原文：** https://arxiv.org/abs/2603.15759v2 · [HTML](https://arxiv.org/html/2603.15759v2)
- **机构：** 德克萨斯大学奥斯汀分校（UT Austin）、华盛顿大学（University of Washington）、FieldAI
- **作者：** Jacob Levy、Tyler Westenbroek、Kevin Huang、Fernando Palafox、Patrick Yin、Shayegan Omidshafiei、Dong-Ki Kim、Abhishek Gupta、David Fridovich-Keil
- **项目主页：** https://sim-dist.github.io/
- **代码：** https://github.com/CLeARoboticsLab/simdist
- **核对范围：** 正文 §I–VI、附录 A–D（专家数据、架构、MPPI参数、分速度真机结果及消融），表I–X和图1–11图注及可提取文本；未逐篇核验引用文献或逐帧观看演示。2026-12-29。
- **通读：** 已完成

## 原文核对

- 带特权状态的仿真专家与训练中的次优 checkpoint 混合，向连续动作片段注入噪声；以仿真奖励、专家价值、动作和原始观测监督世界模型，只在未扰动专家动作上做 BC。编码器 E、历史 C、潜动力学 f、序列奖励 R 和价值 V、动作先验 π 在仿真预训练。动态 Transformer 一次预测 T 个未来 latent，MPPI 用累计奖励与终端价值评分。真机冻结 C/E/R/V/π，以真实下一观测固定编码的 latent 为 stop-gradient 目标，仅更新 f（SimDist+BC 另利用真实示范微调策略先验）。不要求像素重建，网站重建视频来自额外探针而非训练 loss。
- UR5e 3路224×224 RGB+关节状态，64维潜空间、H=T=5、5Hz，100k轨迹/任务，20次评估及45s成功门槛；在线每20回合微调。Go2 12D关节位置目标＋本体/局部高度图，H=T=25，RTX4090M 规划50Hz。作者附录C：4096 env×25000步约100M数据点（不是100M完整轨迹，正文措辞需区分）；专家PPO约490M步，数据生成约7h，预训练约28h / RTX4500 Ada。35.7分钟滑坡三速度合计14/15，预训练0/15；32.1分钟记忆泡沫15/15，预训练5/15；RLPD泡沫失稳未报。仿真消融表I 插孔/桌腿成功0.90/0.85，expert-only等量数据0.10/0.05；重建 loss 0.32/0.21但四足奖励稍增。吞吐约1.5–2倍，相对零样本基线。
- MIT仓库公开 Go2 训练、部署、微调入口、Go2 checkpoint 树；README 明示 manipulation code coming soon。未下载大权重或真实运行。冻结价值可能饱和或错误排序而限制上限；依赖特权仿真监督及覆盖广泛的候选动作。硬件速度不是人形验证。

- **对 wiki 的映射：** [实体](../../wiki/entities/paper-simdist.md)

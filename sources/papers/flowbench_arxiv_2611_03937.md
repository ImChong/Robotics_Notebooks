# FlowBench（arXiv:2611.03937）

> 来源归档（paper）

- **标题：** FlowBench: Counterfactual Imagination Training for Spatial Intelligence
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2611.03937>
- **PDF：** <https://arxiv.org/pdf/2611.03937>
- **代码：** <https://github.com/liuyifan22/FlowBench>
- **入库日期：** 2026-11-04
- **线索来源：** [机器人做错了，奖励模型为什么还在加分？｜附代码与评测入口](../blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)（具身智能小站，2026-11-04）
- **一句话说明：** 围绕假设动作后的场景变化构建反事实空间推理评测，连接室内场景与桌面操作；同时训练视觉语言模型和光流预测模型，考察仿真到真实迁移。

## 开源状态

- **已开源**（步骤 2.5 核查，2026-11-04）：仓库可达（git ls-remote）。

## 核心摘录（公众号转述，未核验原文表格）

- 预测物体移动后，空间关系会怎样。
- 围绕假设动作后的场景变化构建反事实空间推理评测，连接室内场景与桌面操作；同时训练视觉语言模型和光流预测模型，考察仿真到真实迁移。
- 指标：公众号未给具体数字，本页不引用。

## 对 wiki 的映射

- [paper-flowbench](../../wiki/entities/paper-flowbench.md)
- [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../../wiki/overview/embodied-station-2026-11-04-57-papers-technology-map.md)

## 固定原文复核 · 2026-12-12

- **原文：** <https://arxiv.org/pdf/2611.03937v1>
- **核对范围：** 训练数据、两类问答、表 1–4 与附录局限。
- **通读：** 已完成

- **结果边界：** 合成训练可提高文生流任务的预测精度（表 3 最高 +25.2 点），但利用模型想象中间结果没有稳定提高答案表现。
- **复核注意：** 真实视频问答用估计深度/遮罩/轨迹，距离近似；闭源模型答题样本不同。任务只覆盖单物体刚体平移，不能证明一般旋转和形变推理。

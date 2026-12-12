# VagueBench（arXiv:2611.03765）

> 来源归档（paper）

- **标题：** VagueBench: Benchmarking the Robustness of Embodied Agents on Ambient Context Illusions
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2611.03765>
- **PDF：** <https://arxiv.org/pdf/2611.03765>
- **代码：** <https://github.com/stardreaming/VagueBench>
- **入库日期：** 2026-11-04
- **线索来源：** [机器人做错了，奖励模型为什么还在加分？｜附代码与评测入口](../blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)（具身智能小站，2026-11-04）
- **一句话说明：** 删除指令中非必要的背景提示，同时保持任务语义不变，测试上下文依赖；以成对指令检查规划与执行退化，提醒评测不要只覆盖冗长明确的表达。

## 开源状态

- **已开源**（步骤 2.5 核查，2026-11-04）：仓库可达（git ls-remote）。

## 核心摘录（公众号转述，未核验原文表格）

- 指令少说几句，机器人还会做吗。
- 删除指令中非必要的背景提示，同时保持任务语义不变，测试上下文依赖；以成对指令检查规划与执行退化，提醒评测不要只覆盖冗长明确的表达。
- 指标：公众号未给具体数字，本页不引用。

## 对 wiki 的映射

- [paper-vaguebench](../../wiki/entities/paper-vaguebench.md)
- [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../../wiki/overview/embodied-station-2026-11-04-57-papers-technology-map.md)

## 固定原文复核 · 2026-12-12

- **原文：** <https://arxiv.org/html/2611.03765v1>
- **核对范围：** HTML v1 全文、表 2–3、图 12 与 §7.4 真实环境子集。
- **通读：** 已完成

- **结果边界：** 表 2 在改写指令后 Qwen2.5-VL-72B 的 TSR 为 43.51%（下降 15.11 个百分点）；真机扩展子集 77.78%→45.93% 不是同一任务分布。
- **复核注意：** 真机任务较模拟简单、约束不同，不能直接把二者掉点差视为单独由传感器噪声造成。

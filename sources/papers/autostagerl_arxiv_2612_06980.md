# AutoStageRL: From Human Video to Long-Horizon Loco-Manipulation Across Embodiments

- **作者：** Andrew Ting Yan Li、Zhelin Yang、Quentin Rouxel、Fei Chen。
- **机构：** 香港中文大学机械与自动化工程学系。
- **日期与状态：** 2026-12-04，arXiv cs.RO v1 预印本；投稿声明不等同于 IEEE 接收。
- **原文：** [arXiv 摘要](https://arxiv.org/abs/2612.06980v1) · [HTML 全文](https://arxiv.org/html/2612.06980v1) · [PDF](https://arxiv.org/pdf/2612.06980v1)。
- **代码：** [作者仓库](https://github.com/papers0314/AutoStageRL) · [源码归档](../repos/papers0314-autostagerl.md)。
- **核对范围：** v1 正式预印本摘要、§I–VI、图 1–3、表 I–VI、算法 1、仿真评测判据、真机展望与直接相关引用。
- **通读：** 已完成

## 原文要点

- §III：视频只用于解释任务意图、生成阶段计划和奖励，不需要把人的动作重定向到机器人。人仍提供任务观测和机器人命令、物理限位及已有控制器接口。
- §III-C/D、表 I：先测合成状态上的奖励形状；再用短程 PPO 筛选。后继阶段保留接触或抓持所需变量，已完成阶段的奖励按原始权重继续计分。
- §IV–VI、表 IV/V：论文报告 9 个仿真组合、每组合 3 次完整流程、每次评估 48 回合；主结果 68.1%–98.6%。主要基线集中于 B1Z1 抓取举升；真机仍是后续工作。

## 对 wiki 的映射

- [AutoStageRL 独立详情](../../wiki/entities/paper-autostagerl.md)

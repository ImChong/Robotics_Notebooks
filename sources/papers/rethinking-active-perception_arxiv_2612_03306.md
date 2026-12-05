# Rethinking Active Perception with Passive VLMs

- 作者与机构：Sangoh Lee、Sangwoo Mo、Wook-Shin Han（POSTECH）
- 提交日期：2026-12-02
- 原文：[摘要](https://arxiv.org/abs/2612.03306v1) · [全文 HTML](https://arxiv.org/html/2612.03306v1) · [PDF](https://arxiv.org/pdf/2612.03306v1)
- 一手入口：[项目主页](https://leesangoh.github.io/rethinking-active-perception/) · [代码 f88cb53fe](https://github.com/Leesangoh/rethinking-active-perception-code/tree/f88cb53fe8a31fa84a72eee2d1b7903ae3adc591)
- 入库核对：2026-12-05
- **通读：** 已完成
- 归档为摘要，全文请读上方原文。

## 全文证据导航

正文 §3–5：统一观测流程、留出对照与真机；附录 B–G：提示配置、过滤、错误分析和真机动作角色。

表 1 用 758 道场景留出题对比不同探索方式。表 2 用总计 2,420 题、17 类任务，Qwen3.8-27B 的宏平均准确率 72.8%，GT 73.5%；Muse Glimmer-30B 分别 68.3%、70.8%。真机 8 类共 160 题，主动观察 66.9%，初始视角 24.4%，人工提供的参考视角 71.9%；这些是问答而不是操作成功率。

论文筛掉存在位置偏置、场景不一致、物理不稳定等问题的题型；动作接口及预算是实验条件，不能推为通用机器人策略。未复跑仿真或真机。

## 对应知识节点

- [用冻结视觉语言模型重新审视主动感知](../../wiki/entities/paper-rethinking-active-perception.md)

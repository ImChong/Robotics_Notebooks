# RLE-Bench: A Qualifying Exam for Coding Agents as Robot Learning Engineers

- **作者：** Haitong Ma、Chenxiao Gao、Rushi Qiang、Bo Dai、Na Li（哈佛大学、佐治亚理工学院）。
- **原文：** [arXiv:2609.34210v2](https://arxiv.org/abs/2609.34210v2) · [HTML](https://arxiv.org/html/2609.34210v2)，2026-09-29 修订。
- **核对范围：** v2 正文 §§1–5，附录 A 任务卡与附录 B 分项及资源统计；项目 [Run](https://rle-bench.github.io/run/) 对照入口。
- **通读：** 已完成
- **项目与代码：** [RLE-Bench](https://rle-bench.github.io/) · [源码归档](../repos/rle-bench.md)。

## 核对要点

- §3：表 2 中的 51 个任务按 9 族和 4 条工作流组织；开发产物由独立验证器评分。对 wiki 的映射：[执行约定与四类工作流](../../wiki/entities/rle-bench.md)。
- §4、附录 B：原始评分、统一报告的 verifier reward、交互任务成功率是不同量；RLE Index 等权平均四个工作流，不能直接平均九列。未报告的值与测得的零分不同。对 wiki 的映射：[基准选型](../../wiki/queries/embodied-eval-benchmark-selection-loop.md)。
- 附录 A：Task05 的开发检查点不转移，正式评测接收配方并重训；Task08 按分阶段最弱机械臂一类指标校核。全文研究范围限定为仿真。对 wiki 的映射：[仿真评测基础设施](../../wiki/concepts/simulation-evaluation-infrastructure.md)。

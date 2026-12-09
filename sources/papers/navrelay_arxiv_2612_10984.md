# NavRelay: Knowing When to Switch Skills in Compositional Navigation

- **类型：** paper
- **作者：** Liang Zhou、Zhihao Ding、Jinming Li、Ziyi Meng、Cuican Shen、Wenkai Zhao、He Zeng、Minghui Jia、Senhong Huang、Qiwei Xu、Houde Liu。
- **机构：** 智元机器人（AGIBOT）、清华大学（Tsinghua University）、香港理工大学（The Hong Kong Polytechnic University）。
- **版本：** arXiv:2612.10984v1，2026-12-07 12:45 UTC 提交；不是公告批次日期。
- **原文：** [摘要](https://arxiv.org/abs/2612.10984v1) · [PDF](https://arxiv.org/pdf/2612.10984v1) · [HTML](https://arxiv.org/html/2612.10984v1)
- **代码与项目：** v1 未列出 NavRelay 的公开可执行仓库或独立正式项目页。论文引用的 NavGPT-3 等仓库不算 NavRelay 实现。
- **核对范围：** 正文 §I–V、图 1–3、表 I–VIII 及参考文献；该版无单列补充附录。
- **通读：** 已完成

## 核对记录

- §III、图 2、式 (1)–(12)：阶段工具、可中断技能批次与证据检查彼此独立；规划器负责语言语义判断，Harness 核验所引用的执行记录。
- §IV-A–D、表 II–V：固定 OmniNavBench 100 回合，核对 SR 与 CSR 定义、累加消融、路段级及停止率分母。
- §IV-E–F、表 VI–VIII 与图 3：五项附加导航基准分别评测单技；实机为室内 D2 Max 的定性展示。

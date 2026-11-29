# RePace: Reasoning about Demonstration Speedup for Faster Vision-Language-Action Policies

- **作者：** Insup Lee、Hojin Jeon（共同一作）、Sunguk Shin、Seoungbin Bae、Taekwan Kim、Jinwoo Shin、Dongsu Han
- **机构：** 韩国科学技术院（KAIST）、高丽大学（Korea University）、瑞沃世界（RLWRLD）
- **版本：** arXiv:2611.34864v1，2026-11-25；预印本。
- **原文：** [摘要](https://arxiv.org/abs/2611.34864) · [HTML](https://arxiv.org/html/2611.34864v1) · [19 页 PDF](https://arxiv.org/pdf/2611.34864v1)
- **作者核实：** [Insup Lee 的论文列表](https://insuplee.github.io/)列为在审预印本，并指向同一个 arXiv 编号。
- **核对日期：** 2026-11-29
- **核对范围：** v1 §1–5、算法 1、图 1–4、表 1–10、附录 A–D（视觉模板、候选等价判据、动作裁剪、对照设置及计分）。未复现实验。
- **通读：** 已完成

## 原文证据

- §3、附录 A–B：按连续不重叠窗口，对 1/1.5/2 倍分别试算同一重定时器。作者用 Qwen3-VL-32B-Instruct-FP8 提取图像线索，Qwen3.8-27B 读指令和整条记录的窗口证据来选择每个窗口的倍率。输出需通过 JSON 校验；一次修正仍无有效倍率序列时保留原示范。夹爪命令切换不能跨组，指尖还在动时加速因子封顶 1.5。
- 表 2–3：LIBERO 40 任务，每条件 2,000 次，原始示范对照的成功率 97.45%→92.45%，成功步数 151.0→96.0，失败按上限计费后的有效加速 ES=1.257。RoboCasa-Kitchen 24 任务，每条件 1,200 次，成功率 68.1%→64.4%，309.5→213.5 步，ES=1.015；八个抓放任务子组 ES=0.873。
- 表 4、附录 C.6：Franka Research 3 三任务每条件 32 次；成功耗时统计含策略推理、不含重置。叠杯为 41.6→21.4 秒、23/32→22/32。三任务相对原始示范均未提高成功率；相对三种加速基线则持平或更高。
- 表 5、附录 C.4–6、D.1：去掉候选影响输入 ES 为 1.142；去掉视觉 ES 为 1.243。论文头对头设置里只有 RePace 使用指动限速；仿真 DemoSpeedup/VOLT 用 ±4 命令范围且后者无不可得的上下文示例。附录另做了较接近的同重定时设置对照：匀速 1.92 倍 ES=1.212 vs RePace 1.257，压缩比分别为 1.690、1.718。
- **开放情况：** arXiv 正文、附录与作者论文列表未给出可运行的 RePace 仓库、模型或数据链；通用 GR00T 与 Qwen 权重不等于 RePace 复现包。

- **Wiki：** [RePace](../../wiki/entities/paper-repace-demonstration-speedup.md)

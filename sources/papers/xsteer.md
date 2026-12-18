# XSteer: A Benchmark for Robot Policy Steerability

- **类型：** paper
- **作者：** He-Yang Xu、Pingyue Sheng、Xinyao Qin、Yujie Zhao、Jiaxin Fang、Ruoqu Chen、Chenyu Zhang 等，完整名单见 PDF 首页。
- **机构：** COCO Matrix、清华大学、东南大学等。
- **原文：** [作者项目版 PDF](https://xsteerbench.github.io/XSteer_Paper.pdf)
- **版本：** 作者站 40 页 PDF，核对于 2026-12-18，SHA-256 `264e046ca02c06242a7a2b317c1ae4a5938b2f8467716b60ac06221ff9a89b8a`。
- **核对范围：** 正文 §§1–7 与附录 A–D，含评价公式、数据构建、策略配置、配对种子、失败分组及真机表 9。
- **通读：** 已完成
- **项目页：** https://xsteerbench.github.io/
- **官方仓：** https://github.com/CoCoMatrix/XSteer
- **官方数据：** https://huggingface.co/datasets/COCOMatrix/XSteer

## 核心摘录（归纳）

1. §3–4：测试时权重冻结，通过改变线索与原任务配对来区分训练惯性和可引导性；分别测语言/标记、跨布局示范、前次执行历史。对 wiki 的映射：[核心原理](../../wiki/entities/paper-xsteer.md#核心原理)。
2. §5、附录 C：完整任务库 2,020 项与 XSteer-Core 主实验 470 项是不同分母；常规 25 次，前沿智能体按 10 个种子。对 wiki 的映射：[评测](../../wiki/entities/paper-xsteer.md#评测)。
3. §5.4 与附录 D：仿真 GPT-6.2 Sol 在当前完整历史之上再读第一轮记录，从 67.1% 到 83.6%；真机实验对照的是语言指令与额外视觉线索，不是三个赛道的统一成绩。对 wiki 的映射：[评测](../../wiki/entities/paper-xsteer.md#评测)。

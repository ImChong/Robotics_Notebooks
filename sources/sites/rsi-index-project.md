# RSI-Index 公开榜单与可下载数据

- **原文：** <https://rsi-index.sh/>
- **论文：** <https://arxiv.org/abs/2612.23623v1>
- **数据：** <https://rsi-index.sh/data/paper-results.json> · <https://rsi-index.sh/data/paper-suite.json>
- **通读：** 已完成
- **核对范围：** 项目首页全部静态可见文字、评分计算与 FAQ，两个官方 JSON 的结构与结果；直连HTTP200，未运行交互图表或逐项评审全部轨迹。
- **入库日期：** 2026-12-30

站点为 research preview，13基准、104任务，交互 R 1–10（超出论文1–4部分是探索，不是重跑），解释分数不证明跨代持续改进，榜单不等于上游认可。公开 paper-results.json 标明 source novix-science/RSI-Index-Paper revision 26c91f1c32f6584b811a3a061f3da919e11b8f82，figures/robustness_tasks.csv，七模型、13基准、104任务共728 q值，paper-suite含任务定义/来源。

本次独立使用该 JSON 的难度序数和论文权重式，R=1.61复算按顺序60.8801/60.7427/52.8506/52.1740/48.3150/47.6924/46.9881；与论文60.89/60.75/52.83/52.13/48.26/47.65/47.00有小差（最大约0.055），排名一致但非逐值精确复现；R=1–4按0.01扫描仍仅Astra/Sol一对换位。该复算针对官网已归一化分数，不验证原始模型行为；论文的不同阶段时间和硬件预算仍以正文为准。

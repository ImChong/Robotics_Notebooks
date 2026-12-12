# TacMind（arXiv:2611.00455）

> 来源归档（paper）

- **标题：** TacMind: Benchmarking and Modeling Tactile Interaction States for Robotic Manipulation
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2611.00455>
- **PDF：** <https://arxiv.org/pdf/2611.00455>
- **项目页：** <https://tacmind-bench.github.io/>
- **代码：** <https://github.com/Tacmind-Bench/TacMind>
- **入库日期：** 2026-11-03
- **线索来源：** [机器人不仅要完成任务，还要知道哪里出了错](../blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md)（具身智能小站，2026-11-03）
- **一句话说明：** TacMind 围绕精细操作、识别和动态交互构建仿真任务，利用历史触觉预测未来状态并修正候选动作，适合研究触觉在不同扰动下的贡献。

## 开源状态

- **已开源**（步骤 2.5 核查，2026-11-03）：仓库可达（git ls-remote）。项目页 HTTP 200。

## 历史摘录（二手线索；原文核对见下）

- 触觉应当理解交互过程。
- TacMind 围绕精细操作、识别和动态交互构建仿真任务，利用历史触觉预测未来状态并修正候选动作，适合研究触觉在不同扰动下的贡献。
- 指标：公众号未给具体数字，本页不引用。

## 对 wiki 的映射

- [paper-tacmind](../../wiki/entities/paper-tacmind.md)
- [动作感知量化、失败定位与可验证自主：具身智能小站 11-03 期 49 篇阅读坐标](../../wiki/overview/embodied-station-2026-11-03-49-papers-technology-map.md)

## 作者全文核对

- **固定全文：** <https://arxiv.org/pdf/2611.00455v2>
- **核对范围：** 27 页作者全文；方法、实验协议、结果与适用边界，表格或补充细节见下。
- **通读：** 已完成

v2 表 12 在 RTX 5090 上测 30 次；动作专家用 TensorRT + CUDA Graph 的单遍/三遍中位耗时为 4.9/14.0 ms，另有 10.33 ms 流式触觉编码。约 40 Hz 的估计摊销了视觉语言编码，不是完整实机往返时延。

动作专家的吞吐不含完整的感知、通讯与电机链路；六个真实子任务的结果不能并入仿真大套件作为统一成功率。

静态源码复核：[`c3213650`](https://github.com/Tacmind-Bench/TacMind/tree/c32136505ccd13ff919e7bb9623d27617e1466b2)。核对 `benchmark/learning/__main__.py`、`evaluation.py` 与 README（评测入口，不是论文表 12 的速度复测），不等同于运行或验证论文结果。

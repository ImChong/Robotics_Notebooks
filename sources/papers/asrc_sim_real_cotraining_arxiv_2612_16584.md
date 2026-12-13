# Asynchronous Sim-Real Co-training for On-Policy Robot Learning with Limited Real Hardware

- **原文：** [arXiv v1](https://arxiv.org/abs/2612.16584v1) · [PDF](https://arxiv.org/pdf/2612.16584v1) · [HTML](https://arxiv.org/html/2612.16584v1)
- **通读：** 已完成
- **范围：** arXiv v1 正文与相关实验附录，重点核对§III 方法、图 4、附录表 VII–IX。
- **作者/维护方：** Liangzhi Shi、Yinghan Wang、Yitao Wang 等（清华大学、华为）。

## 核对记录

- 方法：异步采集进入分域缓存，随可用性在预设上下界内调整真机占比、优先保留新样本；PPO 把行为策略与最新策略区分，用于直接训练或冻结 π₀.₅ 上的残差适配。
- 实验或发布证据：三项真机操作对照纯真机、静态混合与离策略方法。附录表 VIII–IX 的 Wilson 区间针对固定策略的试验波动，不是跨训练种子置信区间；插销主图另外做三种子。
- 边界：仍需真机在线反馈与复位；不能理解成纯仿真零样本迁移或全程无人工。未核实公开代码。

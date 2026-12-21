# SpikeWAM 原文核对 / Primary-source reading

- **原文：** [arXiv:2612.28804v1](https://arxiv.org/abs/2612.28804v1) · [全文与附录](https://arxiv.org/html/2612.28804v1) · [作者项目页](https://empactlab.github.io/SpikeWAM/)。
- **作者：** Zinan Liu 等；v1 于 2026-12-17 提交。
- **核对范围：** arXiv HTML §1–5、实验表图与项目页，查看方法、实验条件、消融和部署边界；未运行模型。
- **通读：** 已完成

- **机制：** Spike Population Search 用首脉冲采样与膜状态更新重分配搜索；观测迟到时仍可基于当前计划细化，不等于忽略真实观测。
- **结果口径：** 四项 LeWM 目标任务成功率 95.8–100%。相对默认规划器想象转移少 43.9 倍，模型化能耗低 581 倍；不是设备电表数据。
- **边界：** 十步观测延迟下 PushT 与 Reacher 仍有 92.8–93.6% 成功率，局限于作者设置。与 arXiv:2612.09558 同名工作不同；未核实独立可跑的研究代码。

- **发布核查：** 项目页的 Code 链接指向 [EmPACTLab/SpikeWAM](https://github.com/EmPACTLab/SpikeWAM)，核对时只有静态资源、配置标记和项目网页，并未提供训练或推理实现。

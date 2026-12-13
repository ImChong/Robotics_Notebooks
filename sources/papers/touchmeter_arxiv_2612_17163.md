# TouchMeter: Grounding Robotic Reward Models in Physical Interaction Events

- **原文：** [arXiv v1](https://arxiv.org/abs/2612.17163v1) · [PDF](https://arxiv.org/pdf/2612.17163v1) · [HTML](https://arxiv.org/html/2612.17163v1) · [作者资料](https://zijian-wu.github.io/TouchMeter/)
- **通读：** 已完成
- **范围：** arXiv v1 正文与相关实验附录，重点核对表 4、终点评测协议及模态消融。
- **作者/维护方：** Zijian Wu、Mazeyu Ji、Yuelei Li 等（南京大学、SIMATE、Caltech、复旦大学、南方科技大学、上海交通大学、香港科技大学）。

## 核对记录

- 方法：对有光学触觉的片段提取接触关键帧，无触觉时用夹爪状态变化作为近似；训练跨模态 Tactile Bridge Encoder，奖励模型联合预测进度、事件与下一事件倒计时。 冻结 TBE 后接入 Qwen3.5-4B。
- 实验或发布证据：表 4 纯 RGB 的 RBM-EVAL OOD 分类中，VOC-last 0.95、Kendall τₐ 0.74；后一指标度量各轨迹结果质量排序，不是单轨进度误差或控制成功率。 3.84M 操作记录、1.50M 事件索引记录和 5.3M 预训练窗口属于不同统计单位，不能相加或当成触觉采集量。
- 边界：夹爪运动只是接触的代理信号。论文承诺发布代码、模型与数据，未核实可运行公开版本。

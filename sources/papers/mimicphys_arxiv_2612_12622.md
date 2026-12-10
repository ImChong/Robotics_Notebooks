# MimicPhys: Execution-Aware Video Motion Capture for Humanoids with a Differentiable World Model

- **作者：** Zejian Kang、Mingyu Ma、Zekai Chen、Boyang Shen、Jianjie Zhang、Fan Zhou、Yeqiang Wang、Wentao Yang、Chentao Shen、Xiangbo Wang、Jinxiang Chai、Xiangru Huang。
- **院校与团队：** 浙江大学、西湖大学、西北工业大学、北京理工大学、华中科技大学、Rendora LLC、Xmov、上海交通大学、上海创智学院、杭州电子科技大学。
- **版本：** arXiv:2612.12622v1，2026-12-08。
- **原文：** [摘要](https://arxiv.org/abs/2612.12622v1) · [PDF](https://arxiv.org/pdf/2612.12622v1) · [HTML](https://arxiv.org/html/2612.12622v1)
- **核对范围：** v1 全文 7 页，含方法公式、双阶段拟合、参考姿态约束、RefHead 参数化、表 I–II、图 1–5、验证与消融协议。查阅论文发布入口并检索作者实现；未找到可核实的官方源码或权重。
- **通读：** 已完成

## 读数边界

- 表 I 在所有九套方案都有效的帧段比较姿态误差（83,789 个共同转移；按片段等权）；跌倒率分母是全部 451 段，不删除跌倒片段。对最佳局部 FK 基线的 6.1% 是相对误差下降，非成功率差。
- 20 步预测方向一致性为 412/451（91.4%）；不刷新状态延至 200 步时为 64.5%，接近同口径常数基线 64.7%。这是判断局部改动是否改善 FK 的方向一致性，不是整条轨迹的预测精度。
- 八个冻结生成器各训练适配器。相对原始输出八个都改善关节与局部 FK；相对纯姿态适配器，InstantHMR 是例外。123→98 是合计 3,608 次仿真执行里的跌倒计数。
- 图 2 是定性真机照片；所有量化结果来自 MuJoCo Warp。

## 对 wiki 的映射

- [MimicPhys 独立论文详情](../../wiki/entities/paper-mimicphys.md)

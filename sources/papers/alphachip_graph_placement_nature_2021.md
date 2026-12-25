# A graph placement methodology for fast chip design（Nature 2021）及 2020 预印

- **类型：** 作者原始资料
- **链接：** <https://doi.org/10.1038/s41586-021-03544-w>
- **发布：** 2021-06-09（Nature 594, 207–212）；arXiv:2004.10746v1（2020-04-22）
- **核验日期：** 2026-12-25
- **通读：** 已完成
- **核对范围：** 2020 arXiv PDF 15页正文及参考文献；2021 Nature 发布版 PDF 23页（[剑桥课程所载论文原稿镜像](https://www.cl.cam.ac.uk/~ey204/teaching/ACS/R244_2024_2025/papers/Mirhoseini_NATURE_2021.pdf)，DOI、题名、页码吻合，含 Methods、Extended Data Figs1–5、Tables1–6）；扩展数据6张表含图像的页已渲染核对。Nature 官方 HTML 直链不可用，正式版由上述镜像补足。
- **预印：** <https://arxiv.org/abs/2004.10746>
- **官方代码：** <https://github.com/google-research/circuit_training>
## 关键事实与边界

- 强化学习按顺序摆放 macros，netlist 图、节点/边特征、当前宏、约束 mask 为观测；合法网格点为离散动作。完整 placement 后 FD 布置 standard-cell clusters 并计算近似线长、拥塞、密度的加权负值；PPO 更新。RL 训练 proxy 与生产 EDA 的 PPA/QoR 签核分开（原文商用 EDA 评估可达72h）。
- 原版 Table1 五个 TPU block 比较 RePlAce、人工、RL；并非所有指标均改善，例如 Block2 TNS（越小越好）人工98.1ns、RL170ns，功耗3.56W→3.13W、面积830470→694757 µm²。Block3 人工 TNS0.2、RL2.2ns。评测采用相同 clustered netlist、然后 snap/freeze macros 后商用 EDA 布置标准单元。
- Nature Fig1 奖励中线长、拥塞、密度三项；Extended Data Table1 单 block 微调16 GPU、每GPU10 CPU/32 actors、batch64×16=1024、PPO clipping0.2、entropy0.01、gamma1。预训练每block 1 GPU，最大20个blocks。预印方法中旧奖励近似表述与正式版参数不完全相同。
- Extended Data Tables2/3 FD 三段各100步；hMETIS UBfactor5，10次 bisection。Table4 显示拥塞权重提高会牺牲线长。Table5 Ariane 8个随机种子微调的 proxy 均值0.1198/0.9718/0.5729；Table6 SA 18h vs RL6h，报告相对高14.4%线长、24.1%拥塞，proxy 只宜同一block比较。
- 生产结果为作者报告，不是公开代码在所有技术节点均优于工具或人类。Nature 2022 更正更新代码公开入口；2024 Addendum 另述训练条件及初始布局，不属于独立论文实体。

## 知识节点

- [对应独立详情](../../wiki/entities/paper-alphachip.md)

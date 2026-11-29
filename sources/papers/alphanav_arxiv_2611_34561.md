# AlphaNav: Compact Vision-Language Navigation in Continuous Environments via On-Policy Training and Route-Bearing Output

- **作者：** Reshad Ul Karim、Syeda Maliha Tabassum、Md. Khalilur Rhaman（arXiv 元数据与原文署名）、Md Rashad Al Hasan Rony
- **机构：** BRAC 大学（BRAC University）、德国电信人工智能能力中心（AI Competence Center, Deutsche Telekom AG）
- **版本：** arXiv:2611.34561v1，2026-11-25；预印本。
- **原文：** [摘要](https://arxiv.org/abs/2611.34561) · [HTML](https://arxiv.org/html/2611.34561v1) · [PDF](https://arxiv.org/pdf/2611.34561v1)
- **核对范围：** 正文 §1–5、表 1–4 以及附录 S1–S11（闭环计时、控制器、训练配置、数据许可和失败分析）；未重跑。
- **通读：** 已完成

## 核对记录

- §3：以机体系的 24 个环形方向桶表示到路线点的方位，桶间隔 15°。像素路点只有在相机可见时有监督；当前朝向不影响有效的机体系方位标签。单前向读指令、8 张历史 RGB 和当前图像，以标定参数调制特征。
- 表 3 与 §4：R2R-CE 未见建筑三训练种子平均 53.3% SR、49.3% SPL；英语 RxR-CE 40.8% SR、36.4% SPL。种子 42 同权重从原地扫描改为路线方位，39.7%→53.6%；同设置模仿到 on-policy 校正为 43.9%→49.3%。这是两个不相加的对照。
- 附录 S6/S10/S11：RTX 5070 单卡策略调用约 65 ms 中位数、4.3 GiB 峰值；全仿真闭环平均 85.7 ms/决策。训练平均 30.6 GPU 小时，标签渲染一次另计 11.2 小时。控制器在仿真 oracle 方位和停止条件下 99.7%，不是学习系统的成功率。
- **开放情况：** 截至 2026-11-29 未核实作者项目页、AlphaNav 实现或适配权重下载；附录列出基座 Qwen3-VL、Habitat 及数据条款，不等于发布了 AlphaNav。

- **Wiki：** [AlphaNav](../../wiki/entities/paper-alphanav-route-bearing-vln.md)

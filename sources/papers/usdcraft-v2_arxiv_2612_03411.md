# USDCraft v2: Self-Improving Physics-Typed Programmatic Modeling of Everyday Objects for Simulation

- 作者与机构：Chuanrui Zhang、Duomin Wang、Zaijia Yang 等（NVIDIA、NTU、PKU）
- 提交日期：2026-12-02
- 原文：[摘要](https://arxiv.org/abs/2612.03411v1) · [全文 HTML](https://arxiv.org/html/2612.03411v1) · [PDF](https://arxiv.org/pdf/2612.03411v1)
- 一手入口：[项目主页](https://nvlabs.github.io/USDCraft/v2/) · [代码 8522224eb](https://github.com/NVlabs/USDCraft/tree/8522224eb333df7752bd7b8fe291720e3e54e467)
- 入库核对：2026-12-05
- **通读：** 已完成
- 归档为摘要，全文请读上方原文。

## 全文证据导航

正文 §3 方法、§4 表 3–7，附录 A–F 包含类型耦合、试验设置、闭环修复与数据集。

v1 以刚性部件为主，v2 增加混合软硬部件和动作验证。表 3 在 DailyAct 60 件测试资产（52 件可变形）上报告可变形组 98.1% 稳定率和 90.0% 动作成功率，前者按资产、后者按动作运行计。表 6 的静态检查只检出 170 个不稳定资产中的 123 个；表 7 用每项 100 条仿真示范训练策略，UR7e 与 PiPER 的真机测试每配置 20 次。

指标绑定测试动作、材料和 PhysX 设置；不代表实物接触力一致，Newton 支持仍在计划中。未复跑生成、GPU 仿真及真机。

## 对应知识节点

- [USDCraft v2：可自我改进的物理类型化仿真资产生成](../../wiki/entities/paper-usdcraft-v2.md)

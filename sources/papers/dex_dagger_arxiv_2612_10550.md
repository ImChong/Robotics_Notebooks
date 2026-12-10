# Dex-DAgger: Correcting Dexterous Hand Policies with a Compliant Active Leader Glove

- **作者：** Alvin Zhu、Mengda Xu、Yifan Hou、Shenli Yuan、Ken Goldberg、Pieter Abbeel、Linxi “Jim” Fan、Yuke Zhu。
- **机构：** 英伟达（NVIDIA GEAR Lab）、加州大学伯克利分校、得克萨斯大学奥斯汀分校。
- **版本：** arXiv:2612.10550v1，2026-12-07。
- **论文：** [摘要](https://arxiv.org/abs/2612.10550v1) · [PDF](https://arxiv.org/pdf/2612.10550v1) · [HTML](https://arxiv.org/html/2612.10550v1)
- **项目：** <https://research.nvidia.com/labs/gear/dex-dagger/>
- **核对范围：** v1 全文 §§1–7、算法 1、图 1–7、表 1–2、实验与限制，并复核官方项目页及发布入口。
- **通读：** 已完成

## 数据与对照口径

- 初始示范 80 段（手内拧螺丝）或 50 段（其余每项）；一轮加 20 段纠正 episode，而非只纠正 20 次动作。同数量示范对照是按 episode 数匹配，不是等人时。
- 图 6 每条评测柱 20 次真机试验，两种推理种子各 10 次；由六项最终判据做任务均值。纠正不可采集时按基础策略与等量示范两者较高值补入均值，不是成功采样或真实测得的新策略分数。
- 表 2 独立拧紧实验有 5 位操作者、每人 5 段；所量是切换前后指令差，不是末端力误差。

## 对 wiki 的映射

- [独立论文详情](../../wiki/entities/paper-dex-dagger.md)

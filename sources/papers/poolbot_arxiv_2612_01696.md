# PoolBot: A Humanoid Robot for Playing Complete Racks of Pool / 人形机器人打完整局台球

- **作者：** Haotian Meng、Ting Huang、Mingju Gao、Hao Tang。
- **机构：** 北京大学计算机学院。
- **版本：** 2026-12-01，arXiv:2612.01696v1。
- **原文：** [摘要](https://arxiv.org/abs/2612.01696v1) · [PDF](https://arxiv.org/pdf/2612.01696v1) · [HTML](https://arxiv.org/html/2612.01696v1)。
- **核对范围：** v1 正文 §1–6，附录 A–C 的仿真条件、规划与两条控制策略、留出布局和统计方法，重点核对表 1、表 4、表 S7–S8。
- **通读：** 已完成
- **许可：** arXiv 全文为 CC BY-NC-SA 4.0。
- **相关归档：** [官方项目页](../sites/poolbot.md) · [官方代码](../repos/poolbot.md)。

论文在同一物理场景中连续行走、挥杆并读取最终球位。表 1 的方向和速度误差是有效击球中的统计量；表 4 与表 S7 的 405/512 才是留出布局的清台率。预先取消运动学筛选少清 120 局；用理想出球替代机器人提高 14.1 个百分点，却漏掉球杆与台边夹球的接触风险。主要结论不可直接推广到真机、竞赛规则或图像输入。

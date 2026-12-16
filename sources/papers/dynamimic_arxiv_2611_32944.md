# DynaMimic: A Physics-Informed World Model for Humanoid Motion Tracking

- **类型：** paper
- **作者：** Chaoyue Xing、Linyi Huang、Yiting He、Yixuan Yin、Siqi Hou、Yi Zhang、Liyuan Pan、Miaomiao Liu、Daqi Liu
- **机构：** 澳大利亚国立大学、智元机器人、香港科技大学（广州）、北京理工大学
- **提交日期：** 2026-11-24 初稿，2026-12-13 修订为 v2（arXiv 日期）。
- **链接：** [摘要](https://arxiv.org/abs/2611.32944v2) · [HTML 全文](https://arxiv.org/html/2611.32944v2) · [PDF](https://arxiv.org/pdf/2611.32944v2)
- **核对范围：** 核对 v2 正文 §§1–5、附录 A–C，含表 S1–S6；未运行仿真、训练或真机。
- **通读：** 已完成
- **开放状态：** [官方实现与数据](../repos/agibot-dynamimic.md)已发布，未提供预训练权重。[项目主页记录](../sites/dynamimic.md)。
- **对应节点：** [DynaMimic](../../wiki/entities/paper-dynamimic.md)

§3 将接触力与力矩预测、残差力和已知动力学结合，再用 32 步想象更新跟踪策略。§4 分开报告 LAFAN1、同地形输入的 A3 Parkour/GRAIL、消融与 A3 真机展示。全球坐标与根相对 MPJPE 不同；正文七步误差基于各自策略轨迹；附录 C.2 另报共享 A3 SONIC 动作的 32 步预测。C.3 补充三种子和单 H800 训练耗时估计，C.4 分地形完成率，坡面未改善。

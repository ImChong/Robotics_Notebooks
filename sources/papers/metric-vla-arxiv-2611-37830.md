# Metric-VLA 论文一手来源归档

- **英文标题：** Metric-VLA: Closing the Loop Between 3D Object Pose and Action
- **中文标题：** Metric-VLA：闭合三维物体位姿与动作之间的控制回路
- **作者：** Weihang Li、Junwen Huang、Muayad Chalabi、Yuan Feng、Yuming Li、Junsheng Ding、Yuan Tian、Can Lin、Slobodan Ilic、Benjamin Busam
- **机构：** 慕尼黑工业大学、慕尼黑机器学习中心（MCML）、SavorCode、Meta、西门子
- **原文：** https://arxiv.org/abs/2611.37830v1
- **全文 HTML：** https://arxiv.org/html/2611.37830v1
- **PDF：** https://arxiv.org/pdf/2611.37830v1
- **项目页：** https://colin-de.github.io/Metric-VLA/
- **仓库：** https://github.com/colin-de/Metric-VLA （发布占位）
- **版本与日期：** 2026-11-27，v1
- **核对范围：** 论文 HTML 正文 §§1–6，图 1–5、表 1–3，核对目标坐标、位姿编码、三模式滤波、数据协议、对照和局限。
- **通读：** 已完成

## 核对要点

- 当前位姿与目标残差分别进入动作专家；后者进一步调制流时间。目标只在发出命令时建立，跟踪在执行中更新当前对象状态。
- LIBERO-Pose 提供 15K 示范、540 项评测；ROP 提供 2,288 条示范及 121 个真机测试用例。作者报告全预测系统在 LIBERO-Pose 为 71.3%、ROP 为 72.7%，不能与真值 80.7% 的仿真设置混用。
- 现有实验针对单阶段、静态目标；极小平移和旋转在真机上受测量不确定性限制。

## 对 wiki 的映射

- [Metric-VLA 详情](../../wiki/entities/paper-metric-vla.md)
- [项目页核查](../sites/metric-vla.md) · [仓库核查](../repos/colin-de-metric-vla.md)

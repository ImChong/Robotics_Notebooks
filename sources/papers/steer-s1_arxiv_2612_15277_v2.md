# Steer-S1（arXiv:2612.15277v2）

- **类型：** paper
- **原文：** [v2 HTML](https://arxiv.org/html/2612.15277v2) · [v2 PDF](https://arxiv.org/pdf/2612.15277v2) · [历史 v1](https://arxiv.org/abs/2612.15277v1)
- **作者：** Hanyang Yu、Haitao Lin、Qijin She、Wun Lam Yeung、Yu Liu、Yutong Wang、Jingbo Zhang、Zeyu Huang、He Zhang、Zeming Li、Ping Tan。
- **机构：** 香港科技大学、腾讯 Robotics X、福田实验室、吉林大学；以 v2 首页为准。
- **核对范围：** v2 PDF 共 27 页；正文 §§1–5、附录 A–C 的数据与评估口径、表 1–6 及附录的逐任务结果，并与作者项目页、固定源码和公开权重清单比对。
- **通读：** 已完成

## 核对记录

1. §3.1 的六个来源是 InternData-A1、DROID、XDOF、AgiBot World 2026、MimicGen、作者自采示范。项目页给出 6,506 小时，正文写约 6,500 小时。
2. §3.2–3.4 的空间提示叠到当前观测；GPM 监督标注未来帧，未来框随物体移动，运动停顿时不剪掉轨迹。消融只改变目标时 71%→80%。
3. §4.5 / 附录 A：Astra 与 Terra 分别在同一模型内部匹配推理力度和限制；全回合时钟时间包含 VLM 与机器人动作，统计覆盖成功和失败两类。
4. 附录 C：真机为双臂 XTrainer2，头部和两腕 RGB 合成 320×384（宽×高）。有干扰/光照变化时叠碗成功 31/40；井字棋成功定义含合法且不输；对应示范与测试规则不能混为同一套。
5. 附录 B、表 S5–S6 提供逐任务或配对观察；不能从局部的引导演示推断全任务都改善。

## 对 wiki 的映射

- [Steer-S1 详情](../../wiki/entities/paper-steer-s1.md)
- [项目页](../sites/steer-s1.md) · [仓库](../repos/steer-s1.md)

# Beyond Hitting: Learning Diverse Humanoid Badminton Skills with Targeted Return Control

- **一手来源：** [arXiv v1](https://arxiv.org/abs/2612.03794v1) · [全文 HTML](https://arxiv.org/html/2612.03794v1) · [PDF](https://arxiv.org/pdf/2612.03794v1) · [作者项目页](https://beyond-hitting.github.io/)
- **日期：** 2026-12-02（v1）；2026-12-06 核对。
- **作者：** Chenhao Liu、Ningyuan Tian（共同一作）、Leyun Jiang、Kairan Yao、Jincheng Fu、Yu Zhang、Xiaoyu Ren；Phybot Technology Co., Ltd（广州）。
- **通读：** 已完成
- **核对范围：** arXiv v1 摘要、§I–VI、图 1–6、式 1–14、表 I–III；另核对作者项目页的技能与对打演示索引、代码状态。

## 原文位置索引

| 原文位置 | 核对内容 |
|---|---|
| §III、图 2 | 多技能全身策略与技能选择器的训练顺序；动捕、EKF 与高低两档候选截击点 |
| §IV-A | 三个独立 AMP 判别器、相互重叠的训练支持域、退火奖励和关节位置控制 |
| §IV-B、式 9–12 | 五个矩形落区、触球门控、拍球简化碰撞、按落点到区域的距离给奖 |
| §IV-C、式 13–14 | 仿真 rollout 拟合每种打法的期望效用；一球一选，挥拍过程中不换招 |
| §V-A/B、表 II、图 3–5 | 仿真回球和双机器人对打口径；单 AMP、固定规则、无回球目标与 PPO 消融 |
| §V-C、表 II–III | 真机落点和人机回合为两套评测；定向控制在真机退化，§VI 列出外部动捕等限制 |

## 发布状态

作者项目页提供概述、三类挥拍、固定中区的人机对打，以及固定或轮换落区的仿真对比视频。项目页标注 **Code (coming soon)**，未见模型权重、分技能示范数据或可运行部署链接。本次只核原文和公开材料，未运行仿真、训练或真机。

知识归纳：[Beyond Hitting 详情页](../../wiki/entities/paper-beyond-hitting-2612-03794.md)。

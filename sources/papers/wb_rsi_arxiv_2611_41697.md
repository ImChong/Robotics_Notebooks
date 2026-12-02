# WB-RSI: Recursive Self-Improvement for Humanoid Whole-Body Manipulation through World-Model Planning and Active Perception

- **类型：** arXiv 预印本（cs.RO）
- **版本：** arXiv:2611.41697v1；2026-11-30 17:32 UTC 提交
- **原文：** [arXiv 摘要](https://arxiv.org/abs/2611.41697v1) · [PDF](https://arxiv.org/pdf/2611.41697v1) · [HTML](https://arxiv.org/html/2611.41697v1)
- **作者：** Yutian Zhang、Siyuan Ma、Runhan Huang、Hanyu Zhu、Yudong Gao、Boshi Zhang、Fenghua Zhang、Yuhang Ming、Haozhen Chi、Dibo Hou、Xiaojin Huang、Qiaojun Yu；前三位共同一作。
- **机构：** 浙江大学、清华大学、香港科技大学、南加州大学、上海交通大学、上海人工智能实验室（作者项目页列示）。
- **项目页：** [作者项目主页](https://ytydt-reuz.github.io/WB-RSI-Website/)，包含 G1 演示；2026-12-02 核对，代码标为 Coming Soon，未确认公开的实现、训练轨迹和检查点。
- **核对范围：** arXiv v1 全文（21 页），包括主文 §1–5、图 1–5、表 1–6 及附录 A–G 的统一指令接口、封存布局、消融和真机口径；核对作者页署名和代码状态。未重跑仿真或真机实验。
- **通读：** 已完成

## 原文定位

| 原文位置 | 查阅要点 |
|---|---|
| §3、附录 A | 调度、对象坐标系复用、每步观测许可、命令与实测分开记；回合间更新经验和技能 |
| §4.2、附录 B–C | 闭环沉淀使用封存测试；核验记忆、失败防护与受检技能程序分别贡献什么 |
| §4.3–4.5、附录 D–F | 预测器在固定原语上局部选动作；主动感知在独立测量中核验；域外盒子测试另外计算耗时 |
| §4.6、附录 G | Unitree G1 五任务各 20 次，每任务 100 条源轨迹供适配，计分试验不进入训练或选择；论文附录未提供逐次真机轨迹与完整适配配置 |

- [知识详情](../../wiki/entities/paper-wb-rsi.md)

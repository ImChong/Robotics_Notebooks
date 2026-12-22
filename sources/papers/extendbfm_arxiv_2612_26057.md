# ExtendBFM：Extending Behavior Foundation Models for Interaction-Aware Humanoid Control

- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2612.26057v1>（2026-12-16 投稿）
- **HTML：** <https://arxiv.org/html/2612.26057v1>
- **PDF：** <https://arxiv.org/pdf/2612.26057v1>
- **作者：** Kangning Yin、Weishuai Zeng、Xiang Zhuo、Qiang Zhang、Yang Li、Kailin Li、Dahua Lin、Ming Zhou、Weinan Zhang
- **机构：** 上海交通大学、香港中文大学、上海人工智能实验室、上海创智学院、中国科学技术大学
- **项目页：** <https://extendbfm.github.io/>；[已有站点归档](../sites/extendbfm-project.md)
- **核对范围：** arXiv v1 19 页 PDF 和 HTML，正文 §I–V、方法公式、图 1–11、表 I–XII、附录 A（奖励、域随机化、PPO）、B（评估口径及基线）、C（流匹配 planner）、D（闭环评估与失败分类）、E（补充结果）；核对官网仍为待发布按钮。未逐个追索参考文献，也未运行作者未公开的实现。
- **通读：** 已完成
- **入库日期：** 2026-12-22

## 原文要点和 Wiki 映射

1. §III-A–B：联合训练跟踪人体和物体的表面点，actor 只接本体、运动参考及接触标签，不读物体或地形图像。5 个接触标签与有效掩码区分 no-contact 和 unknown。→ 控制接口。
2. §III-C–D、附录 A：231k 动作片段，64×2048 仿真环境；按失败频率重采样，actor/critic 各 3M。→ 数据与训练。
3. §IV-A–C、表 I–IV、X、附录 B：0.5 m 身体跟踪门槛和物体接触一致性共同定义回放成功；物体测试包含 54 条手从未触箱的参考。真实接触结果不同于身体拟合或目标位姿。→ 比较与评测。
4. §IV-D、表 V–VI、XI、附录 C–E：5 Hz planner 产出 1 s Sparse-6 与接触标签；288 闭环仿真回合 75.7% 成功、无跌倒，仍有离开地形和超程；同一冻结 BFM 真机仅展示。→ 部署边界。

已有 [ExtendBFM 节点](../../wiki/entities/extendbfm.md) 从早期项目页升格为论文节点，保留原 ID，不新增重复实体。

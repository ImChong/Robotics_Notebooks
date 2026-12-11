# chasing_autonomy

> 来源归档（ingest）

- **标题：** Chasing Autonomy: Dynamic Retargeting and Control Guided RL for Performant and Controllable Humanoid Running
- **类型：** paper
- **来源：** arXiv
- **入库日期：** 2026-05-03
- **最后更新：** 2026-12-11（原文 PDF 全文复核）
- **核对范围：** 2026-12-11 下载并通读 arXiv:2603.25902v1 PDF 全文（摘要、§I–§III 硬约束动态重定向参考库、§IV CLF-RL 奖励与表 I / IsaacLab + RSL-RL 50 Hz 部署参数、§V Unitree G1 室外 3.3 m/s 与约 2 m/s 实时避障实验、§VI 结论）
- **通读：** 已完成
- **一句话说明：** A pipeline to dynamically retarget human motions and use control-guided RL for performant humanoid running.

## 核心论文摘录（MVP）

### 1) Chasing Autonomy: Dynamic Retargeting and Control Guided RL for Performant and Controllable Humanoid Running (Olkin et al., 2026)
- **链接：** <https://arxiv.org/abs/2603.25902>
- **核心贡献：** Presents a pipeline to dynamically retarget human motions through optimization with hard constraints, generating improved periodic reference libraries from single human demonstrations. Studies the effect of reference motion and reward structure, concluding that goal-conditioned and control-guided reward tracking dynamically optimized human data performs best. Demonstrated up to 3.3 m/s running speed on Unitree G1 robot outdoors with obstacle avoidance.
- **对 wiki 的映射：**
  - [motion-retargeting](../../wiki/concepts/motion-retargeting.md)
  - [humanoid-locomotion](../../wiki/tasks/humanoid-locomotion.md)

## 当前提炼状态

- [x] 论文摘要填写
- [x] wiki 页面映射确认
- [x] 关联 wiki 页面的参考来源段落已添加 ingest 链接

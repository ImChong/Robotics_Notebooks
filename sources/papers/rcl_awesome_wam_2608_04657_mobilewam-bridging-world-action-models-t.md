# MobileWAM: Bridging World Action Models to Mobile Manipulation with Chain-of-Foresight

> 来源归档（RCL Awesome World-Action Models · ``docs/PAPERS.md`` / ``data/papers.json``）

- **列表：** [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- **PAPERS.md：** <https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md>
- **分组：** WAMs
- **编号：** 430/564
- **入库日期：** 2026-09-25
- **arXiv：** 2608.04657
- **出处：** 见清单
- **提交日：** 2026-08-06
- **论文：** <https://arxiv.org/abs/2608.04657>
- **代码：** 未在清单中标注

- **子类 / 象限：** 导航 · 记忆与长时序 · 高效推理与实时控制 · 四象限外
- **Contribution（清单）：** MobileWAM surpasses state-of-the-art mobile manipulation policies on ManiSkill-HAB and fine-tunes to a real ARX Lift2 mobile manipulator across diverse tasks with strong generalization.
- **沉淀到 wiki：** [`wiki/entities/paper-rcl-2608-04657-mobilewam-bridging-world-action-models-to-mobile.md`](../../wiki/entities/paper-rcl-2608-04657-mobilewam-bridging-world-action-models-to-mobile.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2608.04657v2 原文 §1–5 与附录 A–E，含任务拆分、CoF 监督、软路由、时延及失败案例。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-rcl-2608-04657-mobilewam-bridging-world-action-models-to-mobile.md`](../../wiki/entities/paper-rcl-2608-04657-mobilewam-bridging-world-action-models-to-mobile.md)
- 列表实体：[`wiki/entities/paper-rcl-wam-robot-learning-control-survey.md`](../../wiki/entities/paper-rcl-wam-robot-learning-control-survey.md)

## 本批核对

- **机制**　视觉与动作专家逐层共享注意力，动作可读取当前观测，视觉块不读取动作。CoF 在第 4、12、20、30 层串联预测信念特征，部署移除未来视觉与 CoF 分支，动作路由保留移动、操作及共享三个软专家。
- **评测**　ManiSkill-HAB SetTable 七个子任务平均 73.0%，普通 WAM 65.4%，只加 CoF 为 68.9%。ARX Lift2 真机最长任务成功率 15%，基线为 0%。
- **适用范围**　A800 上每次预测 938 ms，真机计算由两张 A800 经网络提供。主要失败包含定位误差和碰撞，论文未验证机载部署。

- [论文页面](https://arxiv.org/abs/2608.04657v2)
- [论文 PDF](https://arxiv.org/pdf/2608.04657v2)

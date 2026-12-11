# RynnVLA-002: A Unified Vision-Language-Action and World Model

> 来源归档（RCL Awesome World-Action Models · ``docs/PAPERS.md`` / ``data/papers.json``）

- **列表：** [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- **PAPERS.md：** <https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md>
- **分组：** WAMs
- **编号：** 470/564
- **入库日期：** 2026-09-25
- **arXiv：** 2511.17502
- **通读：** 已完成
- **核查说明：** 已提取并核对 `arXiv:2511.17502v3` 论文全文及官方仓库 `alibaba-damo-academy/RynnVLA-002 @ e548ccc` 与 HF 权重 `Alibaba-DAMO-Academy/RynnVLA-002`。
- **出处：** arXiv preprint
- **提交日：** 2025-11-21
- **论文：** <https://arxiv.org/abs/2511.17502>
- **代码：** <https://github.com/alibaba-damo-academy/RynnVLA-002>
- **权重：** <https://huggingface.co/Alibaba-DAMO-Academy/RynnVLA-002>
- **开源核查（2026-12-11）：** 仓库已公开训练（Pretokenize / NoPretokenize）、LIBERO 与 LeRobot 评测入口（`eval_solver_libero_continous_w_state.py`、`eval_solver_lerobot_action_head_state.py`、`pretrain_solver_awm_w_ck_action_head.py`），HF 已发布 LIBERO 与世界模型权重。需注意：README 声明 Apache-2.0，但仓库根目录无 `LICENSE` 文件（GitHub API 与 HF 模型卡未标注标准许可证标签）。

- **子类 / 象限：** 联合视频动作建模
- **Contribution（清单）：** RynnVLA-002 finetunes a shared Chameleon backbone for action prediction and action-conditioned image prediction, then adds a parallel continuous-action head. Its strongest evidence is mutual training benefit: better executed policies and better held-out visual predictions. Policy inference uses no imagined-image rol...
- **沉淀到 wiki：** [`wiki/entities/paper-rcl-2511-17502-rynnvla-002-a-unified-vision-language-action-and.md`](../../wiki/entities/paper-rcl-2511-17502-rynnvla-002-a-unified-vision-language-action-and.md)

---

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-rcl-2511-17502-rynnvla-002-a-unified-vision-language-action-and.md`](../../wiki/entities/paper-rcl-2511-17502-rynnvla-002-a-unified-vision-language-action-and.md)
- 列表实体：[`wiki/entities/paper-rcl-wam-robot-learning-control-survey.md`](../../wiki/entities/paper-rcl-wam-robot-learning-control-survey.md)

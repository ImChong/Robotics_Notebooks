# Vision in Action: Learning Active Perception from Human Demonstrations
- **核对范围：** 已提取并核对 arXiv:2506.15666 官方全文（PDF `pdftotext` / arXiv HTML 全文文本）的核心方法、实验设置与局限。
- **通读：** 已完成

> 来源归档（ingest · Robot Learning Paper Notebooks 深读笔记）

- **标题：** Vision in Action: Learning Active Perception from Human Demonstrations
- **类型：** paper
- **笔记链接：** <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/06_Manipulation/Vision_in_Action__Learning_Active_Perception_from_Human_Demonstrations/Vision_in_Action__Learning_Active_Perception_from_Human_Demonstrations.html>
- **分类：** 06_Manipulation
- **arXiv：** <https://arxiv.org/abs/2506.15666>
- **入库日期：** 2026-07-10
- **项目页：** <https://vision-in-action.github.io>
- **代码：** <https://github.com/haoyu-x/vision-in-action>
- **开源核查（2026-09-28）：** 已开源——硬件、VR 渲染、采集、训练与真机部署代码均在仓库
- **一句话说明：** Vision in Action（ViA）是面向双臂机器人操作的主动感知系统，直接从人类演示学任务相关的主动感知策略（如搜索、跟踪、聚焦）。硬件上，ViA 用一个简单有效的 6 自由度机器人颈实现灵活、拟人的头部运动。为捕捉人类主动感知策略，设计了基于 VR 的遥操作接口，在机器人与操作者之间建立共享观测空间。为缓解机器人物理运动延迟导致的VR 眩晕，接口用中间 3D 场景表征，在操作者端实时渲染视角、并异步用机器人最新观测更新场景。这些设计共同支撑了在三个含视觉遮挡的复杂多阶段双臂操作任务上学到鲁棒视觉运动策略，显著优于基线。

## 核心摘录（策展，非全文）

- 本文件为 **Paper Notebooks → 本库 wiki** 的溯源锚点；方法细节请读笔记页与论文 PDF。
- 知识归纳见 wiki 实体页：[paper-notebook-vision-in-action-learning-active-perception-from](../../wiki/entities/paper-notebook-vision-in-action-learning-active-perception-from.md).

## 对 wiki 的映射

- [paper-notebook-vision-in-action-learning-active-perception-from](../../wiki/entities/paper-notebook-vision-in-action-learning-active-perception-from.md)
- 分类父节点：[paper-notebook-category-06-manipulation](../../wiki/overview/paper-notebook-category-06-manipulation.md)

## 参考来源（原始）

- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/06_Manipulation/Vision_in_Action__Learning_Active_Perception_from_Human_Demonstrations/Vision_in_Action__Learning_Active_Perception_from_Human_Demonstrations.html>
- 论文：<https://arxiv.org/abs/2506.15666>

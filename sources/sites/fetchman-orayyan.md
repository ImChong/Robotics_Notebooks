# orayyan.com/fetchman（FetchMan 项目页）

> 来源归档（ingest）

- **标题：** FetchMan: Learning Visual Humanoid Loco-Manipulation Policies from Simulated Experiences
- **类型：** site / project-page
- **官方入口：** <https://orayyan.com/fetchman>
- **论文：** <https://arxiv.org/abs/2608.17027>
- **入库日期：** 2026-08-20
- **再核日期：** 2026-11-30
- **一句话说明：** UCLA 等人形 loco-manip 项目页：150k MolmoSpaces 场景合成数据、BC+Flow-GRPO 两阶段、G1 零样本视频与架构/消融表。

## 资源核查（2026-11-30）

- [作者站点](https://orayyan.com/fetchman.html) 包含合成数据、Flow-GRPO、模型结构、仿真和真机演示，页头 Data & Code 指向[官方实现](https://github.com/omarrayyann/FetchMan)。
- 2026-08-25 归档时仅见占位 README；现有仓库已提供仿真训练及基准，链接 [Ai2 数据](https://huggingface.co/datasets/allenai/fetchman-data) 与 [作者权重](https://huggingface.co/omarrayyann/fetchman)。详见[仓库归档](../repos/fetchman.md)。
- 站点展示的真机片段及论文成功率，不等同于仓库 README 的发布版仿真重放指标。

## 页面公开信息摘录

- **管线：** Stage 1 BC（DINOv3 + DiT delta chunk）→ Stage 2 Flow-GRPO（v2 论文为单物体 32×8、多物体 64×8，使用稀疏任务成功奖励）。
- **数字（页面 Table）：** BC sim manip/loco-manip 75.0/67.0%；BC+RL 79.0/83.0%；真机 loco-manip 56.7%→73.3%。
- **消融：** SigLIP 或 absolute 动作 → 真机 loco-manip 0%。
- **致谢：** Nirvana 提供 G1；Mahi Shafiullah 讨论。

## 对 wiki 的映射

- [`wiki/entities/paper-fetchman.md`](../../wiki/entities/paper-fetchman.md)
- [`sources/papers/fetchman_arxiv_2608_17027.md`](../papers/fetchman_arxiv_2608_17027.md)
- [`sources/repos/fetchman.md`](../repos/fetchman.md)

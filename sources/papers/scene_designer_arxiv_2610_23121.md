# Scene-Designer: Learning Design Intelligence for Agentic 3D Scene Generation

- **作者：** Xuanyu Liu、Hongyan Feng（共同一作）、Miao Pan、Sunlai Chen、Lizhou Liang、Bing Sun、Wenqi Zhang、Xuhong Zhang。
- **机构：** 浙江大学、Universal Identification Technology (Hangzhou) Co., Ltd.（按论文英文署名）。
- **原文：** [arXiv v1](https://arxiv.org/abs/2610.23121v1) · [PDF](https://arxiv.org/pdf/2610.23121v1)，2026-10-16。作者项目页标注 AAAI 2027 主技术赛道接收。
- **项目：** [作者项目页](https://zju-omniai.github.io/Scene-Designer/)；[源码发布与资源档案](../repos/zju-omniai-scene-designer.md)。
- **核对范围：** v1 主文 §1–5、图 1–12、表 1–2及附录 A–G 的问题定义、奖励、数据构建、案例、提示和附加评测。
- **通读：** 已完成

## 核对要点

- Scene-OTA 从人工筛选的 GPT-5.2 + SceneSmith 建造轨迹移除无下游贡献的操作，并回放验证最终状态；提供 1K 场景、35K 操作步骤。Scene-OTC 用分级扰动配对或排序，约 15K 批评训练样例。
- 联合监督得到 Scene-Builder；Scene-GRPO 才是在冻结批评器辅助下优化的策略版本，局部奖励分别比较同父分支和父子改进。
- 论文分别报告碰撞／越界等几何量和 GPT-4 视觉语义打分，不是机器人交互可执行率。

## 对 wiki 的映射

- [Scene-Designer 详情](../../wiki/entities/paper-scene-designer.md)

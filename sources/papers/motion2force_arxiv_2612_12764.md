# Motion2Force: Motion-Conditioned Interaction-Force Augmentation for Humanoid Whole-Body Control

- **原文：** [arXiv:2612.12764v1](https://arxiv.org/abs/2612.12764v1) · [PDF](https://arxiv.org/pdf/2612.12764v1) · [HTML](https://arxiv.org/html/2612.12764v1)
- **通读：** 已完成
- **范围：** v1 全文 §I–V、图 1–8、表 I 与参考文献；2026-12-08 提交。
- **作者：** Dixuan Jiang、Weitao Zhang、Gangyang Li、Xueyang Feng、Yunsong Zhang、Yuanyuan Li、Yu Wang、Zhongyuan Wang、Shiwu Zhang、Wei Gao、Shaqi Luo。
- **机构：** 中国科学技术大学、北京智源人工智能研究院、中国人民大学。
- **官方补充：** [团队项目页与实验视频](https://baai-aether.github.io/motion2force/)（核对归档：[motion2force-project.md](../sites/motion2force-project.md)） · [通讯作者索引](https://luoshaqi.github.io/#publications)。项目页采用匿名送审标题（*Motion-Conditioned Interaction-Force Augmentation for Whole-Body Interaction*，标注 under review at IEEE RA-L），正式书目信息以 arXiv v1 为准，未见录用依据。
- **核对范围：** 全文 §I–V、图 1–8、表 I 与参考文献；2026-12-08 提交；2026-12-24 复核项目页与 `BAAI-AETHER/motion2force` 仓库顶层内容。
- **对应知识页：** [Motion2Force](../../wiki/entities/paper-motion2force.md)

## 核对记录

- §III-A 至 III-C 描述相位依赖的双手力约束与时间耦合采样；§III-D 的公开 [Unitree RL Mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) 是训练底座，不是 Motion2Force 采样器或论文训练配置。项目页未列出该方法专属实现、权重、生成力轨迹下载。[BAAI-AETHER 项目页源码快照](https://github.com/BAAI-AETHER/motion2force/tree/a49784fc73e47f69c57124a6452344ae661f57b9)只含网页与展示资料，不是论文采样或训练源码。
- §IV-A 表 I 的三组覆盖率是模拟接触产生的双手合力向量在汇集样本中的近邻覆盖，不反映逐帧相位一致性、左右手分配或任务成功率。§IV-B 图 7 才是仿真任务和跟踪误差评测。
- §IV-C 与图 8 记录真机演示：约 35 kg 的 Unitree G1，推拉数字是支架加负载或被拉物体质量。抱箱与负重行走分别报告不同条件，未给出与仿真同口径的真机逐负载成功率。

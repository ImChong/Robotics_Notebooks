# Floating-Base Distillation: Accelerating RL Skill Training over Humanoid Whole-Body Controllers

> 来源归档（paper）

- **类型：** paper
- **作者：** Devin Crowley、Aayam Shrestha、Alan Fern
- **机构：** 俄勒冈州立大学（Oregon State University）
- **日期：** 2026-12-11（arXiv v1，提交 IEEE RA-L，不是已接收）
- **原文：** <https://arxiv.org/abs/2612.19425v1>
- **PDF：** <https://arxiv.org/pdf/2612.19425v1>
- **HTML：** <https://arxiv.org/html/2612.19425v1>
- **入库日期：** 2026-12-23
- **核对范围：** v1 PDF 完整10页，摘要、§I–VIII、公式(1)–(10)、图1–6、表I和参考文献；无独立附录。对照 HTML 与作者主页、实验室文献入口。未找到本研究独立项目页、正式代码、权重或数据发布。
- **通读：** 已完成

## 原文要点

- §III–IV：冻结 Masked Humanoid Controller（MHC），保持高层技能到低层的腕臂/根部命令接口一致，训练时用不含腿的浮动基模型替代全身模型。FBC 根部支持力仅是仿真执行接口，不是硬件驱动。
- §V：Direct FBC 手工命令映射无法体现 WBC 自身的滞后和失衡；Mimic FBC 用 4096 个 WBC rollout 的上身真实响应进行 PPO 轨迹对齐，重放命令和末端力而非腿部动作，使用完整 DR 的32维编码。
- §V-F：训练教师时随机施加向下的手部力，模拟持物引起的偏离；技能学习期间由真实仿真箱体接触产生力。只涵盖竖直载荷。
- §VI：五个训练配置，两个站立、两个迈步任务，统一在全身模型及冻结 WBC 的 DR 仿真下评测。站立拿取/放置时失败比例从 Direct FBC 48.8%/61.0% 降为 DR-Aware Mimic 9.8%/9.2%；全身训练基线 7.8%/5.6%。步行任务各配置失败至多4.0%。
- 表I：GPU每环境每策略步的摊销时间，RTX3060 上全身73.4μs、Mimic17.8μs、Direct16.9μs；并行环境数7000/14187/14290。不是单一环境步延迟、推理延迟或完整训练耗时。固定摊销条件下四技能的仿真时间约3.4倍 GPU 提速。
- §VII：只验证 sim-to-sim；此前 MHC/Humanoid Hanoi 的真机研究不能代为证明本文策略真机成功；脚位置有关任务以及投掷、推动不在范围。

## 开放状态

论文 HTML/PDF 可读；本次检查 arXiv 资料与[第一作者主页](https://sites.google.com/oregonstate.edu/devincrowley/home)、[课题组出版页面](https://mime.engineering.oregonstate.edu/research/drl/publications.html)，未核实到与此论文匹配的公开实现。引用的 MuJoCo Warp 或 Humanoid Hanoi 既有仓库不是本文实现。

## 对 wiki 的映射

- [Floating-Base Distillation](../../wiki/entities/paper-floating-base-distillation.md)

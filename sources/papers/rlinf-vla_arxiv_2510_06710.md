# RLinf-VLA（arXiv:2510.06710）

> 来源归档（paper）

- **标题：** RLinf-VLA: A Unified and Efficient Framework for Reinforcement Learning of Vision-Language-Action Models
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2510.06710>
- **PDF：** <https://arxiv.org/pdf/2510.06710>
- **代码：** https://github.com/RLinf/RLinf
- **入库日期：** 2026-10-01
- **一句话说明：** 统一 VLA+RL 训练平台：多模型、算法与仿真环境共用接口，并协同调度仿真、推理与训练算力；RSS 2026 算法侧技术报告。
- **核对范围：** 2026-12-09 核对 arXiv:2510.06710v3 正文及附录中的 PPO/GRPO、调度、仿真训练、单臂实验和扩展设置；静态核对官方启动脚本。
- **通读：** 已完成

## 开源状态

- **已开源**（步骤 2.5 核查，2026-10-01）

## 核心摘录

1. **公众号章节：** 架构模块（[多模空间第二篇盘点](../blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part2.md)）
2. **机构：** 清华大学；北京中关村学院；无问芯穹；北京大学；加州大学伯克利分校；哈尔滨工业大学；中国科学院自动化研究所
3. **文内评测：** LIBERO、ManiSkill、RoboTwin；单臂实机
4. **导读要点：** VLA 强化学习研究分散、难公平对比；RLinf-VLA 提供统一接入与资源编排。

## 对 wiki 的映射

- [paper-rlinf-vla](../../wiki/entities/paper-rlinf-vla.md)
- [第二篇技术地图](../../wiki/overview/vla-weekly-trends-2026-08-10-part2-technology-map.md)

## v3 核对结果

- 表 I：OpenVLA Base 与 PPO 在 ManiSkill OOD 上为 39.10% 与 81.93%；OpenVLA-OFT 在 LIBERO 五套件平均 42.09%→98.11%（GRPO），RoboTwin 所列六项 24.48%→84.63%（GRPO）。
- 图 10：最高 2.27× 为指定模型和系统设置的训练吞吐加速，不是部署控制频率。高频动作应用与仿真耗时可能使更深流水线没有收益。单臂实机为初步部署研究。

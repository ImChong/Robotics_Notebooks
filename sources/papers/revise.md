# ReViSE: From Expert Intervention to Corrective Visual Supervision for Iterative Policy Improvement

- **类型：** paper
- **机构：** 智元机器人、上海交通大学、南京大学、北京航空航天大学、上海人工智能实验室
- **原文：** [arXiv 2612.01887v1](https://arxiv.org/abs/2612.01887v1) · [HTML](https://arxiv.org/html/2612.01887v1) · [PDF](https://arxiv.org/pdf/2612.01887v1)
- **项目页：** https://ursulalujun.github.io/ReViSE-Homepage/
- **代码：** https://github.com/ursulalujun/ReViSE
- **核对范围：** 2612.01887v1，26 页；方法、实验、局限与随文附录，重点见下列对应页。
- **通读：** 已完成

## 核心摘录

1. §3–4 用失败片段的关键帧生成物体定位、接近区域和动作相关的纠错问答，过滤质量并给因目标错误却完成其他操作的轨迹重标指令。纠错问答监督原目标；动作标签应匹配确实执行的行为，不能把失败动作当作原任务专家示范。 对 wiki 的映射：[详情](../../wiki/entities/paper-revise.md#核心原理)。
2. 表 2 的实体零售工位共 162 次测试，Qwen3.5-VLA 真机成功率由 26.54% 到 51.85%，RFT 为 40.12%；71% 左右是指令遵循率而非任务成功率。评估时同时报成功率和指令遵循率，并保留同起始模型与迭代预算。基线和首轮检查点为仓库待发布项。 对 wiki 的映射：[详情](../../wiki/entities/paper-revise.md#评测)。
3. 作者已公开可追溯入口。本次仅静态核对源码，未训练、跑仿真或部署真机。 对 wiki 的映射：[详情](../../wiki/entities/paper-revise.md#工程实践)。

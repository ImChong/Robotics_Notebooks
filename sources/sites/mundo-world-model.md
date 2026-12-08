# Mundo: Towards Customizable World Models

> 来源归档（官方项目主页）

- **项目主页：** <https://mundo-world-model.github.io/>
- **作者技术博客：** <https://huggingface.co/blog/Luo-Yihang/mundo-world-model>（2026-10-23）
- **商汤官方新闻：** <https://www.sensetime.com/cn/news/mundo-robotics-world-model-20261104-1605>（2026-11-04）
- **官方仓库：** <https://github.com/Luo-Yihang/Mundo>
- **复核日期：** 2026-12-08
- **核对范围：** 已通读项目页 Overview、Spatial Exploration、Physical Interaction、Dynamic Simulation、Robotics Application、Technical Details、Contributors、Citation 及简化场景程序；同时核查代码链接与仓库文件列表。交互演示未做逐帧测量或真机复现。
- **通读：** 已完成
- **发布方：** 商汤官方表述为大晓机器人 × 南洋理工大学 S-Lab；详情以作者页署名与官方新闻为准。
- **开放状态：** [论文 v1](https://arxiv.org/abs/2611.37932v1)、[推理实现](../repos/mundo.md)及 [Mundo LoRA](https://huggingface.co/Luo-Yihang/Mundo) 已发布；未确认完整训练数据或全套训练管线公开。

## 项目可核对的展示内容

- 从 1–12 张场景图生成新视角；大型场景支持几十张上下文视图与分段长视频。
- 脚本化修改质量、摩擦、外力、动作，MuJoCo 等引擎给出接触/运动轨迹，类别色代理帧驱动生成视频。
- 机器人演示涉及酒店楼层的目标导航、洗衣房的空间探索与开门动作，以及第一/第三人称机器人操作视频。
- 项目页的 Mundo API 代码是简化示意，可运行入口以实际发布仓库 CLI 为准。

## 对 wiki 的映射

- [Mundo 主实体](../../wiki/entities/mundo-world-model.md)
- [作者技术博客归档](../blogs/mundo_world_model.md)
- [官方 GitHub 归档](../repos/mundo.md)

# InSync 官方项目页 / InSync official project page

- **项目：** https://insync-robotics.github.io/
- **论文：** https://arxiv.org/abs/2612.04415v1
- **代码：** https://github.com/InSync-robotics/InSync
- **模型与数据：** https://huggingface.co/insync-robotics
- **核查日期：** 2026-12-05。
- **核对范围：** 作者站正文、论文和代码入口、模拟器定量结果、双臂 YAM 对比和视频文字说明、参考来源。
- **通读：** 已完成

项目页的两例 YAM 视频不是统计评测。System 2 从 RoboLab 迁移、不追加训练；System 1 用真实遥操作示范微调 π₀.₅，子任务标签由规划器生成并由更大的 VLM 检查。约每五秒读顶置和双腕相机再规划，区别于论文 RoboLab 设定。

公开仓提供仿真训练、评估与两种验证器；作者 HF 组织有 InSync 规划器与 SFT 检查点，以及 EB-ALFRED 训练数据、RoboLab Cosmos3 轨迹条目。不将这些资源当作一键真机部署包。

- [论文归档](../papers/insync_arxiv_2612_04415v1.md) · [源码归档](../repos/insync-robotics.md)

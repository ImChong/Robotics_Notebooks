# AI时代下，入门机器人该从哪里开始？

- **作者：** Zane Hub（微信公众号，第 424 篇原创，2026-12-20 08:00）
- **原始链接：** [微信原文](https://mp.weixin.qq.com/s/IIoEpZyycHEHpXt9R0eF6w)
- **阅读入口：** [ReadGZH 正文提取](https://api.readgzh.site/rd?s=IIoEpZyycHEHpXt9R0eF6w)
- **核对范围：** 浏览器通过 ReadGZH 通读作者、引言、第一至第八节、表格提取文本、配图题注、文末署名与原文链接。技术核对用 ROS 2、Gazebo、Isaac Lab、LeRobot、openpi 的公开文档和 ISO 官方范围页；标准付费全文、配图像素、预算行情和招聘样本未单独作为证据。
- **通读：** 已完成

## 核对说明

- 作者提出先学仿真与系统闭环，再做低成本实机项目，最后引入模仿学习、VLA 或强化学习。这是学习建议，不是统一的工期或岗位门槛。
- [ROS 2 发行版](https://docs.ros.org/en/rolling/Releases.html)与 [Gazebo 发布索引](https://gazebosim.org/docs/latest/releases/)用于核对发行版与生命周期，不将文中版本表当作长期维护的数据。Isaac Lab 3.0 [物理后端说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/concepts/physics_backends.html)确认任务相关的 PhysX、Newton、OvPhysX 支持，不能据此假设所有任务可无损换后端。
- [LeRobot SO-101 文档](https://huggingface.co/docs/lerobot/so101)覆盖装配、主从配置、校准和操作。电源按具体 SKU 和舵机/供电标识核对，不把文章举例的供电规格外推成全系列规则。
- [openpi README](https://github.com/Physical-Intelligence/openpi#requirements) 将推理、LoRA、全量微调分别列为 >8 GB、>22.5 GB、>70 GB，属于该仓库的参考配置，不是所有 VLA 或 ACT 的最低要求。本文未运行训练、推理或实机。
- [ISO 10218-1:2025](https://www.iso.org/standard/73933.html)针对工业机器人本体，[ISO 10218-2:2025](https://www.iso.org/standard/73934.html)针对工业机器人应用及单元；仅核对公开范围，不作适用性或符合性判定。

## 对 Wiki 的映射

- [从最小闭环入门机器人](../../wiki/entities/article-zane-hub-robotics-entry-closed-loop.md)

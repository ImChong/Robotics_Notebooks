# NVIDIA Halos for Robotics｜官方架构与认证资料

- **类型：** site（官方产品页与技术文档）
- **链接：** <https://www.nvidia.com/en-us/ai-trust-center/halos/robotics/>
- **发布日期：** 2026-06-22（机器人版）
- **复核日期：** 2026-12-08
- **核对范围：** NVIDIA 机器人产品页、发布公告和架构技术文；Outside-In 1.4.0 快速入门与已知限制；对照 NVIDIA 检查与认证说明、ANAB 认可范围公告及 Agility 的 Digit 5 集成公告。未读取需注册的 Halos Core 发布包或任何未公开的认证档案。
- **通读：** 已完成
- **代码：** <https://github.com/NVIDIA/halos-outside-in-safety>（Outside-In 蓝图，不是 Halos OS 全栈）
- **沉淀到 wiki：** [NVIDIA Halos](../../wiki/entities/nvidia-halos.md)

## 一手资料入口

- [Halos 平台总览](https://www.nvidia.com/en-us/ai-trust-center/halos/) · [自动驾驶分支](https://www.nvidia.com/en-us/ai-trust-center/halos/autonomous-vehicles/)
- [机器人版发布公告](https://nvidianews.nvidia.com/news/nvidia-announces-halos-for-robotics-the-industrys-first-full-stack-safety-system-for-physical-ai) · [NVIDIA 技术文章：Inside NVIDIA Halos for Robotics](https://developer.nvidia.com/blog/inside-nvidia-halos-for-robotics-a-full-stack-functional-safety-system-for-physical-ai/)
- [Outside-In 快速入门](https://docs.nvidia.com/halos/outside-in-safety/getting-started) · [已知限制](https://docs.nvidia.com/halos/outside-in-safety/known-limitations) · [Halos Core for IGX 注册入口](https://developer.nvidia.com/halos-core-for-igx-access)
- [NVIDIA 系统检查与认证说明](https://www.nvidia.com/en-us/ai-trust-center/physical-ai/safety-certification/) · [ANAB 检查机构认可范围公告](https://anab.ansi.org/anab-expands-nvidias-scope/)
- [Agility Robotics：Digit 5 扩大与 NVIDIA 的合作（2026-10-22）](https://www.agilityrobotics.com/content/agility-robotics-expands-nvidia-collaboration-as-it-prepares-digit-5-for-commercial-scale)
- [开源蓝图源码及白皮书存档](../repos/nvidia-halos-outside-in-safety.md)

## 核对要点

- Halos 是安全体系名称。机器人分支的基础硬件是 IGX Thor，配套 Holoscan Sensor Bridge；软件层是 Halos OS（含 Halos Core、应用和蓝图）。汽车分支的 DRIVE AGX / Hyperion 不是机器人蓝图的运行环境。
- ANAB 公告的是 ISO/IEC 17020 检查机构认可范围。检查结果用于支持第三方认证，不是对任何一台机器人或一个工位的通用认证。
- Agility 公告确认 Digit 5 计划统一采用 IGX Thor，并将 Halos 的组件纳入自己的人员安全检测系统；不等于公开该生产实现或证实整机获证。

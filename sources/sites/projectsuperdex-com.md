# Project SuperDex 项目站

- **类型：** site
- **机构：** Meta Reality Labs Research
- **链接：** https://projectsuperdex.com/
- **GitHub：** https://github.com/facebookresearch/project_superdex
- **入库日期：** 2026-09-09；2026-12-28 复核 v1.2.0
- **核对范围：** 打开首页和 [Lab overview](https://projectsuperdex.com/lab/docs/overview/) 完整可访问文本（标 v1.2.0 stable），确认项目页代码入口、beta 和 sim2real 限制。结合固定 tag 的发布说明及源码；非所有 API 文档逐页通读。
- **代码：** https://github.com/facebookresearch/project_superdex
- **发布：** [v1.2.0](https://github.com/facebookresearch/project_superdex/releases/tag/v1.2.0)，2026-12-18。
- **项目模块：** [Physics](https://projectsuperdex.com/physics/docs/overview/)、[Robotics](https://projectsuperdex.com/robotics/docs/overview/)、[Studio](https://projectsuperdex.com/studio/docs/overview/)、[Lab](https://projectsuperdex.com/lab/docs/overview/)、[Teleop](https://projectsuperdex.com/robotics/docs/latest/unreal/overview/)，另有 Recorder。
- **Lab 文档：** 新项目推荐 JSON+C++ Collector，旧 Gym 保留但计划弃用；RSL-RL PPO、DAgger→PPO，CleanRL/RLlib adapters；示例环境未做 sim2real 验证，不能当作真机策略发布。
- **许可与边界：** Apache-2.0 第一方源码，CC-BY-4.0 文档及资产（例外见许可），可选 mesh CLI GPLv3；非统一商业许可。Teleop 已有可打开 UE 项目和插件；并不证明所有任务真机部署验证。

## 对 wiki 的映射
- [Project SuperDex](../../wiki/entities/project-superdex.md)
- [源码发布核查](../repos/project-superdex.md)
- [Contact-Rich Manipulation](../../wiki/concepts/contact-rich-manipulation.md)
- [DexBench](../../wiki/entities/dexbench.md)

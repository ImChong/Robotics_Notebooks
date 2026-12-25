# OpenXNav 官方项目页与资源

- **项目页：** <https://zyt-aim.github.io/OpenXNav/>
- **作者机构：** 上海交通大学（SJTU）、卓驭科技（Zhuoyu Technology）
- **论文：** <https://arxiv.org/abs/2612.39195>
- **代码：** <https://github.com/ZYT-AIM/OpenXNav>（2026-12-25 README 预告）
- **通读：** 已完成
- **核对范围：** 项目页HTML摘要、架构三模块、配置表、往返路线互动展示及署名；官方代码仓 [固定提交 28d489a06158f19135bad3cd4004be049472490c](https://github.com/ZYT-AIM/OpenXNav/tree/28d489a06158f19135bad3cd4004be049472490c) 完整README和Git树（15个文件，仅README/图像/GIF，无可执行实现或许可证）。未逐一播放全部演示视频，无独立推理/真机测试。
- **核验日期：** 2026-12-25

## 公开内容

官网给出轮足四足、Insta360 X5、Livox Mid-360、Jetson Orin NX、约5m GPS误差、低推理effort 2–5s，并展示室内外连续导航和1.723km送餐。官方README引用 [SCAN-Planner](https://github.com/wuyi2121/SCAN-Planner) 和 [Elevator-LIO](https://github.com/xiaofan4122/Elevator-LIO) 作为底层依赖，已核实 GitHub 入口；没有 OpenXNav 专用调用路径、提示词、数字地图服务配置、权重和原始评测日志。不能以依赖仓代替完整复现。

## 对应节点

- [论文核读归档](../papers/openxnav-arxiv-2612-39195.md)
- [OpenXNav](../../wiki/entities/paper-openxnav.md)

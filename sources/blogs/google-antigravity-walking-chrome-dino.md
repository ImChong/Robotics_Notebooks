# Google Antigravity 与 Walking Chrome Dino：官方案例

- **类型：** 官方技术博客、作者发布、官方演示
- **机构：** 谷歌 DeepMind（Google DeepMind）与 Google Antigravity
- **作者：** 博客 Alvin Zhou、Alex Gruenstein；发布帖 Norman Di Palo
- **日期：** 2026-12-18；**入库：** 2026-12-21
- **原文：** [Google Developers Blog](https://developers.googleblog.com/go-agentic-across-robotics-domains-with-gemini-helium-and-google-antigravity/) · [作者发布](https://x.com/normandipalo/status/2134003238055620883)（[公开存档](https://teapawt.org/normandipalo/status/2134003238055620883)）
- **官方演示：** [Walking Chrome Dino: Gemini Helium](https://www.youtube.com/watch?v=i9DWEDar2ok)
- **核对范围：** 通读官方博客五节、配图说明、上手指引及作者发布全文；读完 119 秒官方演示的全量字幕。主流程以博客与字幕交叉核对；未逐帧审计视频。核对公开插件快照 `d4a1de712f7be21e3838fe1a67ae9b92c97361bb` 的根 README、发现清单、机器人仿真与硬件设计指南及任务检查入口；它不包含可辨识的恐龙专用工程。
- **通读：** 已完成

## 证据定位

- 博客第 5 节与作者帖：开发涵盖 CAD、电子集成、打印与装配、MuJoCo 步态训练、标定和树莓派部署，SO-101 机械臂负责戴帽子。周末完成是团队自报，不是无人工介入计时实验。
- 演示 0:22–0:42：CAD、电子规划、训练及接线；0:48–1:12：人工装配、USB-C 连接器干涉后用照片反馈改设计、加脚垫、树莓派标定与系统辨识；1:16–1:27：第一次步行未达预期，回 MuJoCo 调整与重训后再展示走路和机械臂戴帽。
- 博客中的相机重投影、YAM 系统辨识和其他任务评测并非恐龙指标。开源的是机器人技能仓，不是恐龙的 CAD、BOM、训练配置、权重、树莓派驱动或实机日志。

## 对 wiki 的映射

- [Walking Chrome Dino 官方案例](../../wiki/entities/google-walking-chrome-dino.md)
- [Robotics Antigravity 插件](../../wiki/entities/google-deepmind-robotics-antigravity-plugin.md)

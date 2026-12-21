# OpenAI Voyager Robotics / OpenAI Voyager 机器人评测说明

- **发布方：** OpenAI
- **发布日期：** 2026-12-21
- **类型：** 官方发布页中的机器人评测与演示说明，非论文或复现文档。
- **原文：** [中文机器人章节](https://openai.com/zh-Hans-CN/index/voyager/#coliseum) · [英文发布页](https://openai.com/index/voyager/#coliseum)
- **核对范围：** 中文及英文机器人章节正文、图表标签和演示说明全文；另核对发布页可用性与 [GPT-Ada 系统卡的预览和模型说明](https://deploymentsafety.openai.com/gpt-ada)。未核对视频逐帧或内部原始日志；不将本文视为 RoboColiseum 论文新版本。
- **通读：** 已完成

## 原文要点

1. Voyager 是合作计划，GPT-Ada 是该计划首个提供的模型。发布方称内部真机与配对仿真使用同一组 50 项任务进行比较，涵盖家庭与工厂操作；GPT-Ada 在两种环境的内部比较均优于早期 OpenAI 模型。
2. 图表显示 Real、Simulation、BEHAVIOR-1K、RoboColiseum II。保留内部配对评测与公开仿真基准的口径区别：不把 50 项任务归成真机版 RoboColiseum II，也不把内部比较当作公开榜单名次或横向复现。
3. 取 3D 打印花瓶案例展示用空闲手的腕部相机换角度，辅助另一只手纠偏。58 秒剪辑涵盖四次会话约 73 分钟，原始时长包含连接中断。钢琴单乐段在研究者反馈下，先仿真试动作再上真机，由 59 音漏 12 个变为全对，用时不到 20 分钟；未证明在线权重更新或无人工介入。
4. 机器人章节没有给出 GPT-Ada 机器人运行代码、权重、内部逐次轨迹或实时机器人 API 的可复现规格。不能从演示推断控制频率、延迟分位数或连续生产节拍。

## 对 wiki 的映射

- [RoboColiseum](../../wiki/entities/robocoliseum.md)

# HoloMotion-1.5 技术报告

- **类型：** paper
- **作者：** Yucheng Wang、Min Du、Liu Liu、Zhizhong Su
- **机构：** 地平线（Horizon Robotics）
- **版本：** arXiv:2611.39976v2，2026-12-01；初版 2026-11-29。
- **链接：** [摘要](https://arxiv.org/abs/2611.39976v2) · [PDF](https://arxiv.org/pdf/2611.39976v2) · [HTML](https://arxiv.org/html/2611.39976v2)
- **通读：** 已完成
- **核查范围：** v2 正文 §1–8，重点核对训练阶段、数据覆盖、三轨评测、真实 GPU 时间排除项及 HoloDeploy 对应版本；未运行 GPU 或真机。
- **映射：** [HoloMotion-1.5 独立论文节点](../../wiki/entities/paper-holomotion-1-5.md) · [固定源码](../repos/holomotion-1-5.md) · [官方项目入口](../sites/holomotion-1-5.md)

## 核查重点

- §3 的总规模不等于每步激活；§4 的语料总小时不等于每次训练的实际不同帧覆盖。
- §5 表 2–4 的分项中 HumanTracker 为留出比较，LAFAN1 和 BONES-SEED 使用公开参考参与训练。两个对齐误差榜不等于成功率榜。
- §6 表 5 的预算从制备后参考开始计，启动、记录的编译和保存计入 trainer 时间；不含数据准备、worker 设置和评测。

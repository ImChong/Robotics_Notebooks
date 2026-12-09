# ReEmbody: Cross-Embodiment Robot Learning via Zero-Shot Data Transfer

- **原文：** [arXiv v1](https://arxiv.org/abs/2612.11007v1) · [PDF](https://arxiv.org/pdf/2612.11007v1) · [HTML](https://arxiv.org/html/2612.11007v1)。2026-12-07 首次提交。
- **作者与机构：** Yichen Liu、Guodong Lv、Yintianrun Zhang、Quanwei Zhang、Shilong Li、Hongyu Zhang、Kewei Zhang、Zhengzhe Chen、Jiaming Liu、Leixing Wang、Feixiang Ruan、Daquan Zhou，北京大学。
- **项目与代码：** [作者主页](https://dagroup-pku.github.io/ReEmbody.github.io/) · [DAGroup-PKU/ReEmbody 固定提交 7c9aa2b](https://github.com/DAGroup-PKU/ReEmbody/tree/7c9aa2b43cd29ae5da4bb0140f3771cfb737fa00)。主页及仓库使用另一英文标题，但指向同一 arXiv 编号。
- **核对范围：** 2026-12-09 核对正文 §§1–5、算法 1、图 1–5、表 1–2，以及补充材料的关系模板、目标控制器与检查、真机试验口径和 RoboTwin IK 回放审计。核对固定提交的 README、PIPELINE、示例验收脚本与 FR3 渲染示例入口。
- **通读：** 已完成
- **开放状态：** MIT 代码；仓库提供跨本体数据生成管线和四个 LeRobot v2.1 样例，README 明确不含下游 π₀.₅ 策略训练。未确认论文完整训练数据、各策略权重或全部基准设置均可直接下载。
- **本地检查：** 固定提交官方 `scripts/verify_examples.py` CPU 验证 4/4，通过三视角视频、状态和动作对齐检查；未启用 MuJoCo 场景载入检查，不代表重渲染、训练或实机复现。

## 原文证据与映射

- §3 与算法 1：给定任务族关系模板固定目标与事件顺序，源回放提供抓取、接触与时间证据；二者不可混作同一个自动生成的规范。
- 表 1：S1、Franka 的真机合计分别 47/60、51/60；MuJoCo 对应均值 84.0%、90.0%。真机每任务 20 个固定位置，人工干预计失败。
- 图 4 与表 2：16 个任务—本体组合，控制器和学习策略为不同口径；选定的控制器可读仿真状态，策略使用目标摄像头观测。对应 [ReEmbody 详情](../../wiki/entities/paper-reembody.md)。

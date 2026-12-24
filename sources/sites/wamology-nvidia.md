# NVIDIA WAMology 官方项目、六轴实验与对照页面

- **原文：** [主页](https://research.nvidia.com/labs/srl/projects/wamology/index.html) · [Design axes](https://research.nvidia.com/labs/srl/projects/wamology/design-axes.html) · [Experiments](https://research.nvidia.com/labs/srl/projects/wamology/experiments.html) · [论文 v1](https://arxiv.org/abs/2612.29375v1)。
- **读取日期：** 2026-12-24。
- **通读：** 已完成公开主页与两实验子页的正文、六设计轴数据、模型构建逻辑、配对视频标注及额外实验记录的可访问文本核对；另读论文全文与附录。未独立逐帧看完各视频、未运行训练代码或模型。
- **编排与边界：** [data.js](https://research.nvidia.com/labs/srl/projects/wamology/static/js/data.js?v=2) 是网站数据/表格与附加实验，注释以 12 月 16 日草稿为基础，不将草稿表号视作 v1 表号；[build-logic.js](https://research.nvidia.com/labs/srl/projects/wamology/static/js/build-logic.js?v=2) 仅在已有配置寻找实测结果，并用 unverified 标明未确认条件；[pairs-data.js](https://research.nvidia.com/labs/srl/projects/wamology/static/js/pairs-data.js) 是配对演示元数据；[extra-runs.js](https://research.nvidia.com/labs/srl/projects/wamology/static/js/extra-runs.js) 是额外运行的最佳 checkpoint 与分母记录。它们是展示和数据检索代码，不是机器人训练/策略运行实现。
- **新增可核实数据：** 57,774 过滤 DROID 轨迹，2,889 验证、54,885 训练（15Hz、14,011,265 帧，259.5h）；有效连续窗口段 54,879 条、256.7h。按时间步一次计数，不重复乘相机数，基础视频预训练未计。官方 JS 注 49.9% = 1198/2400（seed 43，50k），60k 平均 45.4%。主页真机视频取 45k checkpoint、每任务四组选择性初始条件，毛巾视频档案仅 18 次/策略，表 4 每任务 20 次统计。
- **差异与限定：** 主页的真机 237ms/块是同 GB300 的同步结果；实验子页称双步、仅 context 的 deployed setting 对应真机，而 arXiv v1 §4.4 指明真实实验四步，因此正文按 v1 真机条件列出并保留差异。RoboDojo Verified 与旧外部榜单不可严格对齐，网站展示的额外 DROID→LIBERO、ABC→RoboDojo 运行独立于论文的单数据源对照。纸面研究称开源权重对照榜，但项目当前明确 **Code / Model weights coming soon**，不能从可访问网页代码推断策略已经开放。

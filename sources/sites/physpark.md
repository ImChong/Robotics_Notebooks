# PhySpark 官方项目页及发布边界

- **项目页：** <https://physpark-nv.github.io/>
- **论文：** <https://arxiv.org/abs/2612.08573v2>
- **机构：** 约翰霍普金斯大学（Johns Hopkins University）、英伟达（NVIDIA）、德州大学奥斯汀分校（UT Austin）、哈佛大学（Harvard University）
- **代码：** 项目页明确标注 **Code (soon)**；静态网站仓库 [physpark-nv/physpark-nv.github.io](https://github.com/physpark-nv/physpark-nv.github.io) 不是训练/推理实现。
- **核对范围：** 2026-12-25 获取完整官方 HTML，核对 Abstract、Simulation（含六观测消融表）、Physics-IQ、Robots（堆叠预测、联合策略、冻结骨干）、Method 全部子节及引用。项目网页仓 main `3cbbe888b9cfb187a56ca4b60f2775ad51bd156d`（213 项非截断 tree），README 和 `static/js/main.js`（blob `e47921283f5a9d4b2c458bed4a61892d56b620fe`）；`Group` 管理已录制等长 MP4 的懒加载、同步、选项卡、方法步骤与图表显示，非模型/仿真运行。未下载视频或做逐帧独立统计。HF API 按 PhySpark 搜索 models/datasets 均空，未见作者训练数据、专用权重地址。
- **通读：** 已完成

官网消融、5尺度选择、RoboTwin7任务表和冻结骨干结果与 v2 PDF 相符。网页资源仅静态展示，没有训练或模型服务入口。不能由项目页的同步视频动画反推实时推理、控制带宽或真机实测；基础 Cosmos/LVP 发布与 PhySpark 专用检查点是不同资源。

- [原文归档](../papers/physpark_arxiv_2612_08573.md)
- [知识节点](../../wiki/entities/paper-physpark.md)

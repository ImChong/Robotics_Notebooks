# CoSiT 官方实验资料

- **原文：** [仓库](https://github.com/cyw-3d/CoSiT) · [固定提交](https://github.com/cyw-3d/CoSiT/tree/92f778913119375b76ea012ac83f6d817b5c6e1d)
- **核对日期：** 2026-12-23
- **核对范围：** 完整 README、CITATION、docs/dataset.md、configs/evaluation.yaml、examples/README.md、grasps.json，results/README.md 与三个 CSV；核查目录和开放程度。
- **通读：** 已完成
- **开放程度：** 官方结果、评估配置与示例清单已公开，未见 LICENSE 或实际训练/推理/仿真代码和权重，全量配对数据未见下载入口。
- **对应节点：** [CoSiT](../../wiki/entities/paper-cosit.md)

三个抓取示例各 133 帧、15 fps、960×360，manifest 附 SHA256；未逐视频独立重算。evaluation.yaml 给出单窗口 33 帧、步长 16，滚动历史自回归；裁剪 320×180，三路等权；real_robot.csv 明确瓶子 CoSiT timing_scope=arm_only，physics engine 推箱 incomplete。不是可运行实现。

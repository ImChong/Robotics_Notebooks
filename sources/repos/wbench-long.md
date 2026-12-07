# meituan-longcat/WBench · wbench-long

- **代码：** [官方子目录](https://github.com/meituan-longcat/WBench/tree/main/wbench-long)
- **固定版本：** [d141c1a](https://github.com/meituan-longcat/WBench/tree/d141c1a7928ebb9d9399b191cc970fb268102b15/wbench-long)
- **项目页：** <https://meituan-longcat.github.io/WBench/long/> · [归档](../sites/wbench-long.md)
- **论文：** [arXiv v1](https://arxiv.org/html/2612.05396v1) · [归档](../papers/wbench-long-arxiv-2612-05396.md)
- **数据：** [项目官方数据卡](https://huggingface.co/datasets/meituan-longcat/WBench-Long)
- **许可：** 根仓 README 将代码和数据标为 MIT；模型权重与第三方实现保留原许可。
- **核对范围：** 2026-12-07 核对子目录 README 与 generate.py、tools/measure.py、main.py、tools/score.py 的制品和执行边界；不声称复跑 GPU 模型。
- **通读：** 已完成

运行链路：generate.py 通过案例流和模型适配器生成 video.mp4 与 log.json；tools/measure.py 读视频、按局部窗口计算相对运动和回访量后写 measure.npz；main.py 使用 L0 标定并产生控制和回访分数。tools/excess.py 处理非目标对，tools/judge_sessions.py 和 tools/stability_sessions.py 分别补充画质及几何结果，tools/score.py 汇总 15 项指标。L0、168 会话 dev 和 840 会话 full 职责不同，勿混合报告；分片和跳过已完成制品见版本化 README。

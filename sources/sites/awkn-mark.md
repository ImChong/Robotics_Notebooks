# EngineAI AWKN-Mark 项目与评测入口

- **类型：** site
- **项目页：** <https://engineai-robotics.github.io/Awaken/awkn-mark/>
- **论文：** <https://arxiv.org/abs/2612.41209>
- **代码（训练与评测接口）：** <https://github.com/engineai-robotics/Awaken-HI>
- **数据：** <https://huggingface.co/datasets/EngineAI-Embodied/Awaken-Human-Sim>
- **评测申请：** <https://engineai-robotics.github.io/Awaken/awkn-mark/eval.html>
- **核验日期：** 2026-12-26
- **核对范围：** 项目总览、任务、系统图、Real2Sim、Leaderboard 与申请页 HTML 和 href；模拟环境按钮明确 coming soon，正式闭环目前内部团队运行，外部可申请；未提交表单或传输模型。
- **通读：** 已完成

实际训练链接指向 Awaken-HI 仓库的专用 `examples/awaken_mark/`，不是完整仿真资产或正式 evaluator。作者公布可用独立 client 合成输入核验接口；官方闭环环境未公开，不应将接口 smoke test 或 held-out offline 数据评估宣称为完整 AWKN leaderboard 复现。

- [论文精读](../papers/awkn_mark_arxiv_2612_41209.md)
- [Awaken-HI 源码及接口](../repos/awaken-hi.md)
- [Awaken-Human-Sim 数据发布](../datasets/awaken-human-sim.md)

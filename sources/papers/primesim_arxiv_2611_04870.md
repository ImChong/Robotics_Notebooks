# PrimeSim（arXiv:2611.04870）

> 来源归档（paper）

- **标题：** PrimeSim: A Generalist World Model Simulator from Large-Scale Cross-Embodiment Demonstrations
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2611.04870>
- **PDF：** <https://arxiv.org/pdf/2611.04870>
- **项目页：** <https://primebottech.github.io/PrimeSim-website/>
- **入库日期：** 2026-11-05
- **线索来源：** [人能稳稳提起的罐子，换一双机器手怎么提？](../blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md)（具身智能小站，2026-11-05）
- **一句话说明：** PrimeSim 用跨平台示范对齐动作与视频帧，再让多个视角交换信息。

## 开源状态

- **部分开源**（步骤 2.5 核查，2026-11-05）：公众号未给代码链接；项目页链接的 PrimebotTech/PrimeSim 经 git ls-remote 可达，是否即论文完整代码未核对。

## 核心摘录（公众号转述，未核验原文表格）

- 让不同视角的模拟相机看见同一次动作。它在世界模型测试中能维持较长的连续预测，但细小位移的局部校准仍落后，使用时值得单独检验。
- PrimeSim 用跨平台示范对齐动作与视频帧，再让多个视角交换信息。
- 指标：公众号转述：它在世界模型测试中能维持较长的连续预测，但细小位移的局部校准仍落后，使用时值得单独检验。

## 对 wiki 的映射

- [paper-primesim](../../wiki/entities/paper-primesim.md)
- [接触丰富的手物重定向、分项泛化评测与手持夹爪示范：具身智能小站 11-05 期 43 篇阅读坐标](../../wiki/overview/embodied-station-2026-11-05-43-papers-technology-map.md)

## 固定原文复核 · 2026-12-12

- **原文：** <https://arxiv.org/html/2611.04870v1>
- **核对范围：** HTML v1 全文、中训与分阶段适配、表 1–3、§6 及测速附录。
- **通读：** 已完成

- **结果边界：** 表 3 在单张 A100-80GB、三视角 288×384、32 可用帧、四步去噪条件下为 10.12 TempFPS / 30.35 ViewFPS。对照未匹配分辨率、滚动窗、去噪步数；画质评测另是 192×256。
- **复核注意：** 项目适配新平台仍需要约 100–200 步梯度更新、使用该平台数据，并非零样本。

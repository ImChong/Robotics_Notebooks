# Cog-WM LHMM: Long-Horizon Mobile Manipulation with Explicit Memory and Predictive Supervision

- **类型：** 论文 / arXiv 预印本
- **原文：** <https://arxiv.org/abs/2612.04008v1>；[PDF](https://arxiv.org/pdf/2612.04008v1)
- **作者：** Scout Shan、Ding Li、Zhaoyang Lu、Lirui Liu、Shuo Zhang、Leon Li、Lei Chen、Jack Yu、Senhua Zhu（前五共同一作）
- **机构：** 具脑磐石（EBKernel Technologies）、美国东北大学、中国科学院大学、卡内基梅隆大学、清华大学
- **版本：** v1，2026-12-02
- **核验日期：** 2026-12-25
- **核对范围：** v1 PDF 33 页，§1–6、图1–4、表1–16、公式1–14、附录 A–H（含存档、内存接口、RSI、训练与部署记录、尝试计数）；另核对官方 1.5 报告、RoboCasa 榜单与原始提交详情。论文附录 B.2 明确 Future-all 原始训练实现不可获取，未找到该项目可公开运行代码/权重；未复现。
- **通读：** 已完成
- **知识节点：** [Cog-WM LHMM](../../wiki/entities/paper-ebkernel-cog-wm-lhmm.md)

## 原文要点

- 历史归档运行的 XR1 SFT 65.00%、完整 Harness 70.60%（各2500 selected-valid 样本），后者含特权仿真进度/几何、同任务经验、额外动作工具与规划计算，不符合官方 agentic 观测约束。第一尝试成功 1755/2500=70.20%，26次附加尝试。
- 当前模块记忆模式 none/frozen/working/hybrid；只有环境反馈更新事实，planner notes 另行标注有效性；冻结历史资源按任务检索。新版分页、失效规则和 RSI 没测单独增益，不能把归档结果归因于此。
- Future-all 单独对 XR1 原有视觉 token 监督 t+20 帧（20 Hz，1 s）特征。5K demos +1.12/+4.32pp，Human300 +0.20/-1.04pp；未提供完整可定位的训练记录，不能与 Harness 增益相加。
- 官方 65.2% 是另一配置，原始提交 1629/2500，明确排除在线任务进度和物体 GT 坐标、保留原生深度与终止反馈；依然为 RoboCasa365 仿真，不是 65.2% 真机成功率。

## 关联原始资料

- [Cog-WM 1.5 与 Bi-Agent 技术报告](../sites/ebkernel-cog-wm-1-5.md)
- [RoboCasa365 原始榜单提交](../sites/ebkernel-cog-wm-lhmm-leaderboard.md)

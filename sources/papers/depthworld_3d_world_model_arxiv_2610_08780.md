# DepthWorld（arXiv:2610.08780）

> 来源归档（paper）

- **标题：** DepthWorld: 3D World Model for Robot Manipulation
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.08780>
- **PDF：** <https://arxiv.org/pdf/2610.08780>
- **项目页：** <https://www.jaibardhan.com/depthworld>
- **代码：** <https://github.com/Jai2500/depthworld>
- **入库日期：** 2026-10-14
- **线索来源：** [机器人越熟练，采集数据越要盯住失败｜附代码与项目入口](../blogs/wechat_embodied_station_34_papers_mulligan_2026-10-13.md)（具身智能小站，2026-10-13）
- **一句话说明：** 先联合校准机器人运动学与多视角外参，再以潜变量空间拼接预测颜色和深度；同预算下优于仅颜色基线。
- **核对范围：** 2026-12-09 核对 arXiv:2610.08780v1 正文 §1–§6 和附录 A–D 的标定、点图监督、公开评估配置及误差定义；静态核对作者仓中的自回归评估入口。
- **通读：** 已完成

## 开源状态

- **已开源**（步骤 2.5 核查，2026-10-14）：项目页链接的 GitHub 仓库可达。

## 原文结果与复现边界

- 标定优化在同一物理机器人跨 episode 共享运动学参数；表 1 的 995 场景中，外部相机相互重投影误差中位数由 5.84 px 降至 0.25 px。
- 表 2 专门测留出 DROID 轨迹上的自回归预测，不测机器人任务完成。RGB+D PM-DPT 的外部/腕部 RGB PSNR 为 24.11/18.00 dB，RGB-only 为 22.63/16.98 dB。
- [代码](https://github.com/Jai2500/depthworld/tree/6823c13ddcd96484de04604da7d52c9e12f5c86c)有 rollout 工具；[作者权重](https://huggingface.co/jaibrdhn/depthworld)与 DROID-3D 标定资产独立分发，后者需按官方说明受控获取。未执行模型。

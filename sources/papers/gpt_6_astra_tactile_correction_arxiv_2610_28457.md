# GPT-6 Astra Tactile Correction（arXiv:2610.28457）

> 来源归档（paper）

- **标题：** GPT-6-Astra Understands Touch and Outperform Vision–Tactile–Language–Action Models
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.28457>
- **PDF：** <https://arxiv.org/pdf/2610.28457>
- **项目页：** <https://gpt-as-tactile-policy.github.io/>
- **入库日期：** 2026-10-31
- **线索来源：** [一张照片变成仿真场景，机器人真能用吗？｜附代码与项目入口](../blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md)（具身智能小站，2026-10-31）
- **一句话说明：** 将专家示范整理成任务指导与触觉参照，再由冻结多模态模型闭环出动作；在五项UniVTAC仿真任务比较策略，效果依赖示范和观测接口。

## 开源状态

- **待发布**（步骤 2.5 核查，2026-10-31）：项目页 HTTP 200，Code 标 Coming soon（curl 扫描）。

## 历史摘录（二手线索；原文核对见下）

- 用示范经验指导触觉纠错。
- 将专家示范整理成任务指导与触觉参照，再由冻结多模态模型闭环出动作；在五项UniVTAC仿真任务比较策略，效果依赖示范和观测接口。
- 指标：公众号未给具体数字，本页不引用。

## 对 wiki 的映射

- [paper-gpt-6-astra-tactile-correction](../../wiki/entities/paper-gpt-6-astra-tactile-correction.md)
- [单图重建仿真、VLA 适配评测与跨形态世界模型：具身智能小站 10-31 期 50 篇阅读坐标](../../wiki/overview/embodied-station-2026-10-31-50-papers-technology-map.md)

## 作者全文核对

- **固定全文：** <https://arxiv.org/pdf/2610.28457v1>
- **核对范围：** 13 页作者全文；方法、实验协议、结果与适用边界，表格或补充细节见下。
- **通读：** 已完成

表 2 是 UniVTAC 五项仿真任务共 500 固定回合：任务均值 93.8%，N0-VTLA 为 96.2%，N0-TWAM 为 84.6%；表 3 的 99% 对 31% 只是 Insert Hole 单项触觉消融。

评测是仿真且依赖人工整理原则；未由该样本证明真机接触安全，也不能把唯一任务的去触觉差距推及其余任务。

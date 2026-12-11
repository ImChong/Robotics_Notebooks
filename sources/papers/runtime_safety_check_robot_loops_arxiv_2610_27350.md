# Runtime Safety Check Robot Loops（arXiv:2610.27350）
- **核对范围：** 已提取并核对 arXiv:2610.27350 官方全文（PDF `pdftotext` / arXiv HTML 全文文本）的核心方法、实验设置与局限。
- **通读：** 已完成

> 来源归档（paper）

- **标题：** Refuses When Asked, Complies When Acting: A Runtime Safety Check for Robot Control Loops
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.27350>
- **PDF：** <https://arxiv.org/pdf/2610.27350>
- **代码：** <https://github.com/Arnav-Gr0ver/Refuses-When-Asked-Complies-When-Acting>
- **入库日期：** 2026-10-31
- **线索来源：** [一张照片变成仿真场景，机器人真能用吗？｜附代码与项目入口](../blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md)（具身智能小站，2026-10-31）
- **一句话说明：** 研究对比机器人动作循环与启动前安全询问，发现同一模型判断不同；小规模真机记录支持增设检查，但检查基于起始帧离线评估，未验证全程防护。

## 开源状态

- **已开源**（步骤 2.5 核查，2026-10-31）：仓库可达（git ls-remote）。

## 核心摘录（公众号转述，未核验原文表格）

- 会拒绝危险指令，未必会在行动前停下。
- 研究对比机器人动作循环与启动前安全询问，发现同一模型判断不同；小规模真机记录支持增设检查，但检查基于起始帧离线评估，未验证全程防护。
- 指标：公众号未给具体数字，本页不引用。

## 对 wiki 的映射

- [paper-runtime-safety-check-robot-loops](../../wiki/entities/paper-runtime-safety-check-robot-loops.md)
- [单图重建仿真、VLA 适配评测与跨形态世界模型：具身智能小站 10-31 期 50 篇阅读坐标](../../wiki/overview/embodied-station-2026-10-31-50-papers-technology-map.md)

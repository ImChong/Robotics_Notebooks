# Agile-WAM（arXiv:2609.20761）

> 来源归档（paper）

- **标题：** Agile-WAM: An Agile Tactile World Action Model for Contact-Rich Robot Control
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.20761>
- **PDF：** <https://arxiv.org/pdf/2609.20761>
- **项目页：** <https://hanchuzhou.github.io/TARO_project_page/>
- **入库日期：** 2026-09-18
- **一句话说明：** 轻量触觉 WAM：共享 latent + vision-tactile-to-action flow matching；9 仿真 + 5 真机；11.9 ms 推理、真机 SR 相对 +29.4%。

## 开源状态

- **待发布**（步骤 2.5 核查，2026-09-18）
- 项目页/arXiv 截至入库日未列可运行代码或仓库不可访问。

## 核心摘录

1. **策展档位：** 深读（[具身小站 10 篇盘点](../../sources/blogs/wechat_embodied_station_10_papers_contact_wm_2026-09-18.md)）
2. **机构：** 加州大学戴维斯分校（UC Davis）；Analog Devices

**对 wiki 的映射**

- [paper-agile-wam](../../wiki/entities/paper-agile-wam.md)
- [10 篇技术地图](../../wiki/overview/contact-wm-10-papers-technology-map.md)

## 版本化原文复核

- **固定原文：** <https://arxiv.org/pdf/2609.20761v2>
- **核对范围：** 正文方法、训练协议、表 I–III、图 4–5 与结论。
- **通读：** 已完成

原文表 III 的 10.35±0.14 ms 来自 RTX 4090、FP32、batch 1 的 50 次推理；动作预测块长 16，但闭环执行其中 8 步后才重新推理。96.62 Hz 是按单次推理时间倒数给出的上界，不是机器人控制环实测频率。

**边界：** 三随机种子按训练过程中最高仿真成功率取平均；真机每任务 20 轮，不能将定性恢复示例当作单独的恢复成功率。

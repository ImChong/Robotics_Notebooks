# Keeping Contact（arXiv:2610.36961）

> 来源归档（paper）

- **标题：** Keeping Contact: Task-Adaptive Friction Margins for Bimanual Non-Prehensile Manipulation
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.36961>
- **PDF：** <https://arxiv.org/pdf/2610.36961>
- **项目页：** <https://keeping-contact.github.io/>
- **入库日期：** 2026-10-28
- **线索来源：** [人类视频怎样变成机器人能用的动作经验？](../blogs/wechat_embodied_station_59_papers_human_video_to_robot_experience_2026-10-28.md)（具身智能小站，2026-10-28）
- **一句话说明：** 用有符号摩擦距离衡量接触力距滑移边界的余量，再依据任务力矩需求自适应调整。

## 开源状态

- **项目页未列 GitHub**（步骤 2.5 核查，2026-10-28）：项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。

## 历史摘录（二手线索；原文核对见下）

- 双臂倾斜物体时留足摩擦余量。通过二阶锥规划分配接触力，并用真机物性变化与模型失配实验检验稳定接触。
- 用有符号摩擦距离衡量接触力距滑移边界的余量，再依据任务力矩需求自适应调整。
- 指标：公众号转述：通过二阶锥规划分配接触力，并用真机物性变化与模型失配实验检验稳定接触。

## 对 wiki 的映射

- [paper-keeping-contact](../../wiki/entities/paper-keeping-contact.md)
- [潜在动作、免渲染事件仿真与机器人评测：具身智能小站 10-28 期 59 篇阅读坐标](../../wiki/overview/embodied-station-2026-10-28-59-papers-technology-map.md)

## 作者全文核对

- **固定全文：** <https://arxiv.org/pdf/2610.36961v1>
- **核对范围：** 8 页作者全文；方法、实验协议、结果与适用边界，表格或补充细节见下。
- **通读：** 已完成

表 II 标称设置、轻重物体及两种质心偏移均 5/5，无余量 0/5；固定余量在标称 5/5，但质心减 10% 时 0/5。违规率以采样点为分母。

每设置五次，固定余量失败试次因提前终止不列某些力统计；已有证据针对双接触倾转，不是一般动态搬运的稳定性保证。

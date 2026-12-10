# GenHOI: Contact-Aware Humanoid-Object Interaction by Imitating Generated Videos without Task-Specific Training
- **核对范围：** 已提取并核对 arXiv:2606.12995 官方全文（PDF `pdftotext` / arXiv HTML 全文文本）的核心方法、实验设置与局限。
- **通读：** 已完成

> 来源归档（ingest · Loco-Manip 8 篇周报 第 03/8）

- **标题：** GenHOI: Contact-Aware Humanoid-Object Interaction by Imitating Generated Videos without Task-Specific Training
- **类型：** paper
- **Loco-Manip 分类：** 02 生成与仿真数据
- **机构：** 香港科技大学（广州）；中国科学技术大学人工智能研究院；香港大学；新加坡国立大学
- **出处：** 2026-06 · arXiv:2606.12995
- **论文链接：** <https://arxiv.org/abs/2606.12995>
- **入库日期：** 2026-06-14
- **维护备注：** 本工作 **GenHOI**（arXiv:2606.12995）与站内 [SimGenHOI](../../wiki/entities/paper-notebook-simgenhoi-physically-realistic-whole-body-humano.md)（Paper Notebooks 待深读）为 **不同论文**，勿合并节点。
- **一句话说明：** 现实感知 → 生成 HOI 视频 → 提取接触关系与物体轨迹 → 转机器人优化目标；生成视频作 **交互线索** 而非直接可执行轨迹。

## 核心摘录（策展，非全文）

- **在 Loco-Manip 地图中的位置：** 02 生成与仿真数据，编号 **03/8**。
- **公众号导读要点：** 价值在 **接触时机/接触点**；视频生成与接触识别误差需后续优化与控制兜底。

## 对 wiki 的映射

- [paper-loco-manip-03-genhoi](../../wiki/entities/paper-loco-manip-03-genhoi.md)
- [loco-manip-category-02-synthetic-data](../../wiki/overview/loco-manip-category-02-synthetic-data.md)

## 参考来源（原始）

- 论文：<https://arxiv.org/abs/2606.12995>
- 微信公众号编译：[wechat_embodied_ai_lab_loco_manip_8_papers_survey.md](../blogs/wechat_embodied_ai_lab_loco_manip_8_papers_survey.md)

## 项目页与开源状态核查（2026-07-22）

- **论文：** arXiv:2606.12995；项目页 <https://genhoi-humanoid.github.io/>。
- **代码：** 项目页未列官方 GitHub/可运行代码。
- **关键数字：** 四类物体平均成功率 76.7%，平均 hand-contact point error 0.22 m；HDMI 学习约 70 min，GenHOI 约 1 min 51 s；VLM 关键帧选择 Doubao 95.0%、GPT-5.5 96.7%。
- **wiki 深化：** [paper-loco-manip-03-genhoi](../../wiki/entities/paper-loco-manip-03-genhoi.md)。

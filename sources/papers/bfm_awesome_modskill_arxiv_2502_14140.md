# ModSkill: Physical Character Skill Modularization

- **核对范围：** 2026-12-30 复核 arXiv:2502.14140v1 预印本 14 页，包括正文 §1–5、表 1–4、图 1–7 和附录的实现、分组、逐关节误差及下游训练曲线。另核对作者项目站与固定仓库版本。评测分数采用论文表格，未复跑。
- **通读：** 已完成

> 来源归档（ingest · awesome-bfm-papers 第 16/41）

- **标题：** ModSkill: Physical Character Skill Modularization
- **类型：** paper
- **BFM 分类：** 02 Goal-conditioned 学习（[awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers)）
- **出处：** 2025 · arXiv
- **论文链接：** <https://arxiv.org/abs/2502.14140>
- **代码/项目：** N/A
- **索引来源：** [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) · [具身智能研究室 BFM 41 篇编译](../blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md)（<https://mp.weixin.qq.com/s/Ei32la_vo0UW9Y_QCAqB2g>）
- **入库日期：** 2026-05-26
- **一句话说明：** 技能模块化、可组合，避免基座内部技能缠成一团黑箱。

## 核心摘录（策展，非全文）

- **在 BFM 技术地图中的位置：** 02 Goal-conditioned 学习，编号 **16/41**。
- **公众号导读要点：** 技能模块化、可组合，避免基座内部技能缠成一团黑箱。
- **读者动作：** 方法细节以论文 PDF / 项目页为准；谱系对照见 [BFM 41 篇技术地图](../../wiki/overview/bfm-41-papers-technology-map.md) 与 [Behavior Foundation Model](../../wiki/concepts/behavior-foundation-model.md)。

## 对 wiki 的映射

  - [behavior-foundation-model](../../wiki/concepts/behavior-foundation-model.md)

## 参考来源（原始）

- 论文：<https://arxiv.org/abs/2502.14140>
- 策展列表：<https://github.com/friedrichyuan/awesome-bfm-papers>

## 2026-12-30 原文复核

- [v1 PDF](https://arxiv.org/pdf/2502.14140v1)日期为 2025-02-19。本次下载 PDF 的 SHA-256 为 `69a37bd1c85c6985d08ce543f5c8cb5cdd4728fcc1a5f22f457449c1cb00b96b`。作者公开代码 README 标注 ICCV 2025。
- §3 与补充材料将 24 刚体分为五个身体部位。按部位的状态参与注意力，64 维单位范数嵌入驱动各自的控制器。各部位控制输出拼接为全身 PD 目标。生成自适应采样从失败序列的 HumanML3D 文本出发，附录配置每条合成三条样本。
- 表 1 AMASS-Test 全身跟踪，ModSkill/PHC+ 成功率 99.3%/99.2%，全局 MPJPE 32.2/36.1 mm。表 2 的三点 VR 测试 ModSkill/PULSE 成功率同为 93.4%，全局 MPJPE 83.2/88.6 mm。
- 表 3 中由仅模块化到加注意力再到加生成采样，全局 MPJPE 35.9 → 32.4 → 32.2 mm，最后一步成功率同为 99.3%。表 4 ModSkill/PULSE 的归一化回报在转向、触达、击打分别为 0.93/0.92、0.79/0.77、0.88/0.88。
- 附录约 20 亿环境步，单张 A6000、3,072 并行环境，控制 30 Hz、Isaac Gym 仿真 60 Hz。作者以 0.5 m 平均关节误差作为提前终止条件，提示阈值可能掩盖局部误差。没有真实机器人试验。
- [项目页归档](../sites/modskill.md) · [官方训练与评测源码归档](../repos/modskill.md)
- 微信公众号编译：[wechat_embodied_ai_lab_bfm_41_papers_survey.md](../blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md)

# Instant-RUA: Less Reasoning through Skill and Program Reuse

- **类型：** paper
- **原文：** [arXiv:2612.46283v1](https://arxiv.org/abs/2612.46283v1) · [PDF](https://arxiv.org/pdf/2612.46283v1)
- **项目页：** https://chenkangjie1123.github.io/Instant-RUA/
- **代码：** https://github.com/chenkangjie1123/Instant-RUA
- **核对范围：** v1 正文、表1–4、附录 A–R 的实验与分析（PDF 28 页）；官方项目、仓库和公开记录，未重新运行物理仿真
- **通读：** 已完成

作者 Kangjie Chen、Xiangyu Li（共同一作）、Boyi Sun 等，Boyang Wang 通讯；小鹏汽车、中国科学院大学、清华大学、香港中文大学、北京大学。

§3 区分预制库与空库在线复用；将成功的已执行工具调用编译为程序，图像/深度俯视局部匹配分别估计接触偏移。平面目标按距离和调用顺序归属锚点，高度、腕姿和远端过渡保持原值。预制库可优先匹配手工几何技能或用 utility 选择器；在线只用历史成功程序的匹配，不更新参数。局部修复失败再把新观测、状态与剩余预算交给 Fast-RUA，不重置场景。

表1：固定库六套仿真 368 次，304→353 成功（82.6%→95.9%），301 共同成功 55.16→6.53 秒（8.44×）；计入失败 131.58→21.11 秒/成功（6.23×）。在线 24 变体各6次，138→137/144，含首次 3.70×、计失败 2.80×；112/120 回访无需模型。作者披露已有布局曝光、任务几何先验、仿真 robot mask，匹配 36 个预留无库布局仅30/36平局，不能称通用新任务检索。附录 Q：LIBERO 家族 224 次首达成功193→210，释放后末0.5s连续成功187→201。附录 O：准备9.39 worker-hours，不计入主表；现实速度限制投影5.53×非真机实测。另有 RoboDojo 与 RoboCasa365 仿真小试验，未见真机数据。

- **对 wiki 的映射：** [Instant-RUA](../../wiki/entities/paper-instant-rua.md)

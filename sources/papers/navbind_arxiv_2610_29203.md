# NavBind: Diagnosing Instruction-Action Binding at Route Forks in Navigation VLAs

- **原文：** [arXiv:2610.29203v2](https://arxiv.org/abs/2610.29203v2) · [HTML](https://arxiv.org/html/2610.29203v2) · [PDF](https://arxiv.org/pdf/2610.29203v2)，2026-10-22 修订。
- **作者：** Josh Qixuan Sun、Xiaoying Xing、Yurun Chen、Huaiyuan Weng、Wentao Zhu、Mark Crowley。署名机构为滑铁卢大学、西北大学、上海交通大学和宁波东方理工大学。
- **核对范围：** v2 正文 §§1–8、图 1–3、表 1–7 及局限。
- **通读：** 已完成
- **开放范围（2026-12-16）：** 原文公开，研究使用既有模型检查点。原文和[第一作者发表列表](https://realjoshqsun.github.io/)未提供可确认的 NavBind 代码或其分叉数据下载入口；不把上游模型代码当作本评测实现。未运行仿真或真机。

## 来源要点

- §4：从英文 R2R-CE、RxR-CE 获取同场景、同向共享段后分开的路线，用 FGR2R 和 Landmark-RxR 注解切分指令。保留在各受测模型原生动作尺度下四步内参考动作存在差异的上下文，共 1,648 对来源路线、3,252 个上下文。
- §§5–6：分别比较原生解码动作序列、固定参考动作在两个指令下的似然，以及注意力与梯度归因覆盖区域。固定参考评分使用相同的前序参考动作；视觉归因的目标跟随指令切换，不是因果检验。
- §7 表 1：Uni-NaVid 官方 RxR-CE val-unseen 到站成功率 56.1%，为四个受测检查点最高；在本研究分叉诊断中，85.79% 的成对上下文生成相同动作序列。StreamVLN 对应值 54.4%、32.41%，其双向参考似然都改善的比例为 80.38%，Uni-NaVid 为 29.15%。
- §7 表 2–7 区分更长已走前缀、左右对转、动作分歧位置、原配/重组指令和换入场历史的情况。作者提醒重组接缝可能不自然，四步不能覆盖长程恢复，原生步幅不同。

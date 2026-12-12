# TouchBridge（arXiv:2610.40349）

> 来源归档（paper）

- **标题：** TouchBridge: Tactile-Conditioned Human-to-Robot Transfer for Dexterous Manipulation
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.40349>
- **PDF：** <https://arxiv.org/pdf/2610.40349>
- **作者：** Zhang, Haozhe, Zhang, Gu, Zou, Zirui, Chen, Yuzheng, Wu, Jinlong, Hu, Zixuan, Zhang, Jianke, Hu, Yucheng et al.
- **arXiv 评论栏：** （无）

- **入库日期：** 2026-11-02
- **一句话说明：** TouchBridge：从人类交互中学习接触感知灵巧操作。

## 开源状态

- arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布）（2026-11-02，仅核对 arXiv 摘要页）

## 核心摘录

1. **策展来源：** [【10.26-10.30前沿论文动态】Manipulation 57篇](../blogs/wechat_senlanke_weekly_manipulation_2026-10-26_30.md)
2. **周报所述问题：** 人类操作示范能够提供动作信息，但机器人还需要学习接触发生的位置和方式，才能准确执行灵巧操作。
3. **周报所述创新点：** 研究将人类交互中的接触信息与机器人动作学习结合，使策略能够利用接触相关表示进行灵巧控制。
4. **arXiv 摘要（英文节选）：** Human demonstrations offer an efficient and scalable source of data for dexterous robot manipulation, but differences in sensing and hand morphology complicate the transfer of contact-rich interactions. We present TouchBridge, a hardware--software co-designed framework for human-to-robot data transformation. A wearable human demonstration interface and a corresponding robot interface establish cross-embodiment correspondence in visual and fingertip tactile sensing.

**对 wiki 的映射**

- [paper-touchbridge-contact-aware-dexterous-human-interaction](../../wiki/entities/paper-touchbridge-contact-aware-dexterous-human-interaction.md)

## 2026-11-02 一手摘要核验（草稿）

- 依据 arXiv v1 摘要：Tac-Retarget 利用触觉保留接触斑的空间关系；四项真机任务平均成功率 72.5%，等量遥操作示范为 77.5%，采集速度快 7.0 倍。
- **未完成：** 尚未通读全文及相关可运行源码；实验协议、局限、项目流程图与源码时序图仍需核验，不能视为完整 ingest。

## 作者全文核对

- **固定全文：** <https://arxiv.org/pdf/2610.40349v2>
- **核对范围：** 11 页作者全文；方法、实验协议、结果与适用边界，表格或补充细节见下。
- **通读：** 已完成

v2 表 II 的重定向接触误差 Tac-Retarget 4.667 mm、DexPilot 6.354 mm、去接触图 6.659 mm；图 10 则在每任务 60 条转换示范下比较真机执行与预训练效果，非同一指标。

仅在配有两只 Wuji Hand 的 Moz1 双臂及四个任务验证；不需要任务级机器人示范不代表不依赖机器人控制、传感标定或已有预训练。

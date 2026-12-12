# G1Exo 组合操作（arXiv:2610.26169）

> 来源归档（paper）

- **标题：** Compositional Humanoid Manipulation through Isomorphic Teleoperation and Independent Skill Routing
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.26169>
- **PDF：** <https://arxiv.org/pdf/2610.26169>
- **作者：** Yiming Wang, Peixian Yang, Lifeng Zhuo, Lai Wei, Xinling Du, Kun Song, Weiming Wang, Daolin Ma
- **arXiv 评论栏：** （无）

- **入库日期：** 2026-10-26
- **一句话说明：** 基于同构遥操作与独立技能路由的组合式人形操作。

- **通读：** 已完成
- **核对范围：** [arXiv v1 固定全文](https://arxiv.org/pdf/2610.26169v1)；9 页，第 I–VI 节、图 1–7、表 I–II 与参考文献。
- **PDF SHA-256：** `3197e47116a2b95fe1b8f7e4c4d94af200de888f1489da45634aec53e4b2bc75`

## 原文复核与适用边界

- 第 III 节：左右臂七自由度同构硬件直接传递关节构型；Fig. 6 在 10 人 × 10 试次/条件中检查瓶子收拢和篮筐夹持，比较的是 G1Exo 与 Pico 4 VR-IK 人机界面。
- 第 IV 节：共享专家池但左右臂独立路由；VLM 完成判定及调度与扩散动作输出是不同模块。
- 表 I 的七个双臂组合得到 60%–85%（HS-MoDP），不能泛化到任意组合；表 II 的完整柜体流程在两种示范接口下为 65%（G1Exo）与 35%（VR-IK）。论文声明审稿后将发布硬件设计和实现，本次未定位正式发布。

## 开源状态

- arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布）（2026-10-26，仅核对 arXiv 摘要页）

## 核心摘录

1. **策展来源：** [【10.19-10.23前沿论文动态】人形／四足39篇](../blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-19_23.md)
2. **周报所述问题：** 分别采集的左右臂技能难以自由组合，而为每种双臂技能组合重新示范成本过高。
3. **周报所述创新点：** 提出共享专家池、左右臂独立语义路由的扩散策略；设计 G1Exo 同构外骨骼直接采集关节级接触操作数据，并通过语义调度器交替执行操作与身体重定位。
4. **arXiv 摘要（英文节选）：** Humanoid manipulation requires reusable arm skills, yet demonstrating every possible skill combination is impractical. We present Humanoid Semantic Mixture-of-Experts Diffusion Policy (HS-MoDP), which composes separately demonstrated arm skills through independent semantic routing over a shared expert pool. This design preserves arm-specific skill control while sharing action-generation parameters across arms.

**对 wiki 的映射**

- [paper-isomorphic-teleop-skill-routing-humanoid](../../wiki/entities/paper-isomorphic-teleop-skill-routing-humanoid.md)

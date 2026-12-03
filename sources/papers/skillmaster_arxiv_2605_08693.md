# SkillMaster: Toward Autonomous Skill Mastery in LLM Agents

- **原文：** [arXiv v3 正文](https://arxiv.org/html/2605.08693v3) · [PDF](https://arxiv.org/pdf/2605.08693v3)，2026-09-30 修订。
- **作者：** Min Yang、Jinghua Piao、Xu Xia、Xiaochong Lan、Jiaju Chen、Yongshun Gong、Yong Li。
- **核对范围：** 2026-12-03 核对论文正文、表 1–2、§2 方法与 §3 实验，附录训练配置、对照、公平性、成本及测试期管理；检查官方仓库公开入口和主要 rollout 模块，未复跑。
- **通读：** 已完成
- **代码：** [官方仓库](https://github.com/sduyangmin/Skill-Master)，固定提交 `fae462207d36712e0334c2a45d7c99e634031947`，根目录 MIT。公开 ALFWorld、WebShop 训练入口及监督 Parquet 数据。训练示例要求本地 SFT 检查点；示例指向的初始技能库与 ALFWorld 探针数据路径未随该提交检出，未验证依赖或权重下载。

## 核心摘录

- §2：结束回合后用轨迹指导技能管理；对照原库、临时改动库在同类保留探针上的成功与步骤效率，按平均改善及方向一致性衡量效用。分流归一后共同优化同一策略。
- §3：表 1 区分成功率与 WebShop 连续得分，表 2 补充搜索问答。移除效用奖励或使用混合归一会降低报告表现；冷启动 SFT 的影响亦很大。
- 附录 K–N：效用评估增加训练成本；有控制实验区分额外复盘计算与真正的技能管理。测试期编辑不具备训练时的效用验证，适用范围不等同于开放长期部署。

**对 Wiki 的映射：** [SkillMaster](../../wiki/entities/paper-skillmaster.md)。

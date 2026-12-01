# Self-Improving Embodied Agents: Making the Leap from Virtual to Real Worlds

- **类型：** 综述与概念框架；RoboProbe 官网发布的 2026 年 11 月稿
- **机构：** 清华大学、北京大学、香港科技大学（广州）、阿德莱德大学、RoboProbe
- **原文：** [官方 PDF](https://roboprobe.org/assets/paper.pdf)
- **官方解读：** [RoboProbe 博客](https://roboprobe.org/blog/self-improving-embodied-agents/)；[站点核验](../sites/roboprobe-eva.md)
- **执行团队：** Chang Dong、Jiatong Xia、Wenxuan Song、Lishan Yang、Jiajun Liu、King Hang Wong、Fuhao Li、Yikai Qin、Wenze Wang、Mingjian Liang、Junlin Hao、Yue Chen、Yutao Ouyang、Wenbo Zhang。Dong、Xia、Song 和 Zhang 为核心贡献者，Wenbo Zhang 为项目负责人。
- **顾问团队：** Huazhe Xu、Chao Yu、Hao Dong、Flood Sung、Xionghui Chen、Haoang Li、Shiyu Huang、Feras Dayoub、Minh Hoai、Lingqiao Liu、Mengdi Xu；Mengdi Xu 为通讯作者。
- **核对范围：** 官网 74 页 PDF，正文 §1–7（含表图、EVA 冷启动、验收条件和开放问题），参考文献用于核对实例归属，另核对官方博客；PDF 未标公开版本号或 arXiv 编号。
- **通读：** 已完成

## 原文要点

1. §2/Fig. 4、7、8：区分单任务的观察—执行循环、跨任务的改进循环与改变改进过程本身的严格递归。EVA 在离线扩展虚拟环境之后提出冷启动，再让真机经验在线回流。
   - **对 wiki 的映射：** [EVA 的两阶段流程与递归判据](../../wiki/entities/paper-eva-self-improving-embodied-agents.md#核心原理)。
2. §3–4：环境部分覆盖复位、资产/场景构建、神经仿真、任务课程与评测；执行部分从策略训练转到 System 2、代码生成、模型动作与多机器人协作。
   - **对 wiki 的映射：** [机制与实验对比](../../wiki/entities/paper-eva-self-improving-embodied-agents.md#评测证据与对比)。
3. §5–7：整理环境、基座、执行框架和本体的更新证据；关注未见任务验收、固定改进器基线、相同真机预算，以及部署端延迟、失败、成本与安全。
   - **对 wiki 的映射：** [局限与风险](../../wiki/entities/paper-eva-self-improving-embodied-agents.md#局限与风险)。

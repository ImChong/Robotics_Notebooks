# Unsupervised Discovery of Kinematics-Regularized Action Abstractions for Robotic Manipulation

> 来源归档（paper / arXiv 全文核对）

- **标题：** Unsupervised Discovery of Kinematics-Regularized Action Abstractions for Robotic Manipulation
- **类型：** paper
- **作者：** Weiyuan Liu, Zhexi Wen, Zhi Hou, Bing Han, Zelin Nie, Zhibin Zhao, Xuefeng Chen
- **arXiv：** [2612.28315](https://arxiv.org/abs/2612.28315)（v1，2026-12-17）
- **原文链接：** https://arxiv.org/html/2612.28315
- **项目页：** https://xiaolanliu.github.io/Discovery-of-Action-Abstraction/
- **代码仓库：** https://github.com/xiaolanliu/Discovery-of-Action-Abstraction（仅静态网站，明确说明不含训练/推理实现与权重）
- **机构：** 西安交通大学（XJTU）、大晓机器人（Ace Robotics）
- **入库日期：** 2026-12-28
- **核对范围：** 已通读 arXiv HTML v1 全文（第 I–V 节：Abstract、Introduction、Related Work、ELBO 变分目标、进度对齐 B 样条运动模板、前向–后向分段推断、GRU 因果记忆路由与置信自适应执行步长、EM 后验细化、RoboTwin/RoboDojo/真机四任务与少样本迁移实验、消融与专家分工分析及 Conclusion）并核查项目仓 README。
- **通读：** 已完成
- **二手线索：** [具身智能研究室年末 39 项目盘点](../blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 核心摘录

1. **变分无监督技能发现**：耦合条件动作重构（拉普拉斯似然/L1）与进度对齐共享 B 样条运动模板 $\Phi_k(u)=B(u)W_k$（基于刚体 $\mathrm{Log}$ 映射与累计几何行程归一化），并用精确前向–后向推断与 Viterbi 解码联合求技能归属和变长边界。
2. **因果记忆路由与自适应执行**：以 Qwen3-VL-4B 为共享视觉–语言骨干、每技能配 65M MLP 专家；线上用状态查询注意力 + 共享 GRU 因果路由，并按置信度 $p_t$ 动态截断执行步数 $E_t=\mathrm{clip}(\lceil \eta/(-\log p_t)\rceil)$；EM 阶段以专业化专家似然与因果先验重新细化边界。
3. **仿真与真机指标**：RoboTwin 发现 4 个技能，平均成功率 **90.7%**（Clean 91.04% / Random 90.38%）；RoboDojo 发现 5 个技能，平均分 **12.68** / 成功率 **9.09%**（Long-Horizon 24.30 / 16.17%）；AgileX CobotMagic 四真机任务（各 50 次）平均成功率 79.5%，其中整理毛巾 34/50（完成度 0.82）远超 $\pi_{0.5}$ 的 16/50（0.44）。
4. **边界与局限**：Open 维度成功率仍仅 1.58%，跨未见任务规格泛化有限；学习到的技能尚缺面向智能体调用的显式目标接口。

## 对 wiki 的映射

- [Discovery-of-Action-Abstraction 论文实体页](../../wiki/entities/paper-discovery-of-action-abstraction.md)
- [年末 39 项目技术地图](../../wiki/overview/embodied-ai-year-end-39-projects-technology-map.md)

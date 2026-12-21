# GrimoDex：跨本体灵巧操作的机器人使用代理 / GrimoDex: How Far Can Robot-Use Agents Reach in Cross-Embodiment Dexterous Manipulation?

- **原文：** [arXiv:2612.28344v1](https://arxiv.org/html/2612.28344v1) · [作者项目或补充页](https://oscarhuangwind.github.io/GrimoDex/)。
- **作者：** Wenhui Huang、Tianyu Li、Yuman Gao、Daoyuan Zhu、Jianfei Yang。
- **核对范围：** §1–6：观测边界、技能蒸馏、配对消融、仿真评测与局限；HTML 未列独立附录。
- **通读：** 已完成
- **未获得的独立材料或局限：** Bench2Dex 是仿真；作者把实物验证留到后续。榜单不等于有官方程序下载，也不能证明跨任意手型。

## 技术与实验核对

物理层提供构型知识和手势，探索者可查询阶段反馈但看不到评测器代码、种子和真值布局；主代理、实现者与审查者将部分成果晋升至手册或通用原语库。任务程序冻结后不读任务记忆。

Bench2Dex 26 项、12 种臂手组合；四种扰动各 50 回合，预算为专家长度的 1.5 倍。成功率 80.3%、LSCR 91.6%、总分 86.4；TouchWAM-preview 69.3%、85.1%、79.0。开发阶段 26 项探索约 123 亿 token；部署省调用不等于开发便宜。

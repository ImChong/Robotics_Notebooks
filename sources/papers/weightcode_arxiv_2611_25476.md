# WeightCode: Installing New Capabilities into Neural Networks via Weight-Space Programming / WeightCode：通过权重编程为神经网络安装新能力

- **类型：** 论文（预印本）
- **论文编号：** [arXiv:2611.25476](https://arxiv.org/abs/2611.25476)
- **原文：** [v2 正文 HTML](https://arxiv.org/html/2611.25476v2) · [v2 PDF](https://arxiv.org/pdf/2611.25476v2) · [v1 PDF](https://arxiv.org/pdf/2611.25476v1)
- **代码：** https://github.com/Gen-Verse/WeightCode
- **项目主页：** https://gen-verse.github.io/WeightCode/
- **公开数据：** https://huggingface.co/datasets/Boom5426/WeightCode
- **版本日期：** v1 2026-11-19；v2 2026-11-26。
- **v2 作者：** Bo Li、Taoyong Cui、Bob Zhang、Mengran Li、Chengyang Zhang、Yang Zhang、Pheng Ann Heng、Wanli Ouyang、Pengfei Li、Luxia Zhang、Zhenfei Yin、Yingcheng Wu、Ling Yang。Bo Li、Taoyong Cui 同等贡献，Taoyong Cui 为项目负责人，Bob Zhang、Zhenfei Yin、Yingcheng Wu、Ling Yang 为通讯作者。
- **v2 机构：** Bo Li（澳门大学／新加坡国立大学）；Taoyong Cui、Pheng Ann Heng、Wanli Ouyang（香港中文大学）；Bob Zhang（澳门大学）；Mengran Li（中山大学）；Chengyang Zhang（四川大学）；Yang Zhang（新加坡国立大学）；Pengfei Li（Beijing Medical University，按论文署名）；Luxia Zhang、Ling Yang（北京大学）；Zhenfei Yin（牛津大学）；Yingcheng Wu（斯坦福大学）。
- **核对日期：** 2026-12-01
- **核对范围：** 原有 v1 正文与附录归档上，对照 v2 的首页署名、摘要、第 3–5 节、表 2–3、8、11、13 与附录相关协议；核对官方仓库固定提交的许可证、README 与复现入口。数值为作者报告，未在本次 ingest 独立复现实验。
- **通读：** 已完成

## 核心论文摘录

1. **定义：** 冻结语言模型依据已训练网络的参数与任务知识编写可执行权重程序；程序读取目标网络及少量经验，生成特定网络的参数更新。该主协议不进行梯度训练；程序不是把同一个数值权重差分生硬复制到不同模型。
2. **候选验证：** 使用有限候选/检查预算与保留原任务能力的约束选择编辑，独立留出测试检验新任务收益及旧任务回归。不符合门槛时保留基座。
3. **SCAN：** “jump” 从只会孤立命令到组合命令，2568 条新命令精确匹配 0.0%→99.8%；1000 条旧命令 99.6%→99.6%；803975 个参数中改变 257 个。
4. **BabyAI：** 从 8 个示范提取新技能，报告新任务成功率 0%→98.4%；属于模拟指令环境，并非真机任务。
5. **视觉鲁棒性：** ImageNet ResNet-18 在 64 个噪声+64 个干净样本条件下，高斯噪声的两个权重程序净增益 +10.47 / +17.62 个百分点，八种微调基线最好 +8.67；对比度降低的两次程序为 +8.84 / +14.26，微调最好 +3.38。须同时看噪声准确率与干净准确率，不能只比较单项。
6. **机制：** CIFAR-10-C 的 ViT-Lite 实验在已有网络空闲通道中设置噪声门控；消融主要门控后净增益由 +31.75 降到 +10.05 个百分点（论文分析集）。
7. **程序迁移：** 对五个独立训练的同类网络重新执行同一程序，可保留原增益约 83–110%；直接复制数值差分在独立训练设置下几乎无收益；但共享预训练初始化的 ResNet-18 对照保留复算收益的 96% / 87%（选择集）。
8. **接续：** 让后继程序读取已编辑网络，报告第二轮增益 +5.2 至 +14.5 个百分点、既有能力变化 ≤0.23 个百分点；不等于证明无限可递归自改进。
9. **失败与边界：** 附录报告合成操作组合测试仅 5.95%，以及 CIFAR-100 五个增量新类实验 17.20%（低于对照 21.70%）。部分有限差分探索被明确排除在主要“无需梯度”主张之外。研究未报告真实机器人部署。

## 对 wiki 的映射

- [WeightCode：权重程序安装新能力](../../wiki/entities/paper-weightcode.md)

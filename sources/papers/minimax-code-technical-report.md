# MiniMax Code: Harness Engineering for Agent Efficiency

- **类型：** 技术报告
- **机构：** 稀宇科技（MiniMax）
- **作者：** MiniMax Code 团队
- **原文：** [英文 PDF](https://github.com/MiniMax-AI/minimax-code/blob/328e8f73de9aa993a94533d7f387b953cd0d0456/docs/MiniMax_Code_Technical_Report.pdf) · [中文 PDF](https://github.com/MiniMax-AI/minimax-code/blob/328e8f73de9aa993a94533d7f387b953cd0d0456/docs/MiniMax_Code_Technical_Report_ZH.pdf)
- **项目页：** <https://code.minimax.io/about>
- **代码：** <https://github.com/MiniMax-AI/minimax-code>
- **核对范围：** 固定提交的英文 PDF，53 页，正文 §§1–9，附录 A–F；重点复核表 15、质量门槛、附录 D.2 的完整回合及 F.2 的配对评测。中文 PDF 为补充入口。
- **通读：** 已完成

## 核对摘记

- §2 定义按整个测试集的可验收工作与消耗计量效率；价格加权和原始 token 不可混为一谈。
- §§3–5 给出上下文、协调与复用机制；三层证据强度不同，后两层不能从 token 实验直接推导。
- §6.5、附录 D.2 给出相同 M4 检查点以及快照和完整回合的评分；同一模型并不意味着各框架的默认执行策略一致。
- §8 讨论跨工作负载的外推、注意力的代理指标和复用层证据不足；不可视为生产环境的独立有偿实测。

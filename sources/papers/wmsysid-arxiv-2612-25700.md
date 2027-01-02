# WMsysID：基于世界模型的系统辨识 | World-Model-Based System Identification and Adaptive Humanoid Control

- **类型：** paper
- **链接：** https://arxiv.org/abs/2612.25700v1
- **原文：** https://arxiv.org/pdf/2612.25700v1
- **HTML：** https://arxiv.org/html/2612.25700v1
- **项目主页：** [WMsysID](../sites/wmsysid.md)
- **代码：** [公开的浏览器演示](../repos/wmsysid-web-demo.md)
- **作者：** Wenxi Chen、Vittorio Pastore、Alessandro Roncone、Mac Schwager。
- **论文署名机构：** Foundation Future Industries, Inc.（Foundation Robotics），首页在四位作者下方统一列出。
- **版本：** 2026-12-16，arXiv v1。
- **通读：** 已完成
- **核对范围：** v1 正文、表 I–VI、附录 A–D、作者项目页和演示仓库。
- **知识节点：** [WMsysID](../../wiki/entities/paper-wmsysid.md)

首页脚注注明 Wenxi Chen 在 Foundation Robotics 实习期间完成此工作，并列出其博士培养单位及两位作者的教职单位。个人任职口径如下。

| 作者 | 作者或机构主页核对 |
| --- | --- |
| Wenxi Chen | 普渡大学博士候选人，Foundation Robotics 研究实习。[作者主页](https://wenxichen2746.github.io/portfolio/) |
| Vittorio Pastore | Foundation 技术人员，负责全身控制。[作者主页](https://www.vittoriopastore.com/) |
| Alessandro Roncone | 科罗拉多大学博尔德分校副教授。[校方主页](https://www.colorado.edu/cs/alessandro-roncone) |
| Mac Schwager | 斯坦福大学副教授。[校方主页](https://aa.stanford.edu/people/mac-schwager-0) |

- **2027-01-02 原文复核：** v1 15页、式(1–10)、正文I–VI与附录A–D。附录D的179维九段动作辨识按512留出分为256温度拟合与256检验，80%后验区间覆盖71–76%（跨动作温度5.97）。无信息时σ上限1/√12≈0.289并非误差上限；85难辨识参数组关节摩擦/armature/连杆质量仍差于中点，5→20s窗不能解决模型偏差，模型只捕捉20–30%这些参数响应幅值。NumPy示例 H=[[100,90],[90,100]], κ=1 时完整Laplace边际σ=.158753，diag=.094491；H交叉100时秩亏且完整σ=.209822，说明对角近似低估。示例为独立数学演算并非论文实测。

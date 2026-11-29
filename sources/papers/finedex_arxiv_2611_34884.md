# FineDex: Bridging Fine-Grained Human-Object Interaction Generation to Dexterous Humanoid Manipulation

- **作者：** Yujia Zeng、Yuxin Chen、Yuzhen Song、Runhan Huang、Chensheng Peng、Yiyang Shao、Koushil Sreenath、Masayoshi Tomizuka、Yilun Du
- **机构：** 加州大学伯克利分校、哈佛大学
- **版本：** arXiv:2611.34884v1，2026-11-25；预印本
- **原文：** [摘要](https://arxiv.org/abs/2611.34884) · [HTML](https://arxiv.org/html/2611.34884v1) · [PDF](https://arxiv.org/pdf/2611.34884v1)
- **项目：** [项目与代码开放状态归档](../sites/finedex-project.md)
- **核对范围：** v1 全文 §1–5、图 1–6、表 1–5、参考文献；区分 HOI 生成、浮动手与 G1 仿真、固定摆放下的真机演示。未自行运行仿真或实机。
- **通读：** 已完成

- §3.1：用文本、关节物体的表面几何、初始状态和手指解剖锚点条件化扩散生成；独立手指编辑通过双轨迹共享初始噪声与掩码合并，触点再优化解决指定接触和排除非指定接触。
- §3.2：生成轨迹先按交互网格重定向，再作为接触程序候选、排序和辅助手摆位的先验。多模态代理在动力学随机化的数字孪生评估并修改程序，重试高分候选，最终冻结程序，无在线重规划。
- 表 2/3：FingerBench 固定搜索规划器的浮动手 FC-SR/Robo-SR 是 21.9%/19.2%；不是表 3(a) 的不约束手指任务成功率。直接重放的浮动手/G1 成功率为 6.2%/13.3%，Astra 规划并演练后为 75.0%/42.2%。
- §4.4–5：G1 + Wuji Hand 2.2 的左手中指程序在固定摆放下连续 5/5；不代表其他物体配置、指令或闭环扰动下同样成功。指定手指会缩小可行解，臂展与腕部跟踪仍是限制。

- **Wiki：** [FineDex](../../wiki/entities/paper-finedex.md)

# JevBot: Embodied Decision Models as Efficient Robot-Use Agents

- **论文：** <https://arxiv.org/abs/2612.38446>
- **全文：** <https://arxiv.org/pdf/2612.38446v1> · <https://arxiv.org/html/2612.38446v1>
- **版本：** v1，2026-12-23，24 页（文内预印本日期 12-24）。
- **作者：** Tianshan Zhang、Arsh Chawla、Akira Zhao、Yue Yang、Hao Tang、Zeyu Zhang。
- **机构：** 北京大学（Peking University）、Maincode Research。
- **项目页：** <https://aigeeksgroup.github.io/JevBot/>
- **代码：** <https://github.com/AIGeeksGroup/JevBot>
- **模型：** <https://huggingface.co/AIGeeksGroup/JevBot>
- **核对范围：** 通读 v1 PDF 24 页，§1–5、参考文献、附录 A–J、Fig.1–14 说明及 Table 1–17；核心代码与权重目录另见仓库归档，未运行模型或闭环。
- **通读：** 已完成

## 原文摘录与技术脉络

- §3、附录 F/G：Matilda Decision v1 的最终隐藏状态增加八段分类线性头，3×200 + 3×144 + 2 + 2 = 1036 logits。当前末端状态、四视角 RGB、指令及最后三次关键帧输入；论文 Table 17 的1m工作空间和姿态量化定义，默认贪心评估。
- §4.1/附录 E：PerAct 规则筛关键帧并离散回放过滤。97.3k 训练关键帧，三阶段 BC 8.5h、40更新 RL 9.2h（均4×B200）。二值任务奖励、同初态8轨迹分组、动态过滤、top5 与 DAPO 非对称裁剪。
- §4.2/4.3/Table 1–5、附录 A–D：1800次测试1064成功；四次均值59.1±1.6%。BC 53.6%，3D 输入 ActiveVLA 91.8%，不能笼统称 SOTA。精密及多同类目标任务低至0–2%；无路径不是主要失败原因（7%回合至少一次）。
- §4.5/Fig.5/附录 J：RM75、Inspire EG2-4C2、D435/D405；在已标定 RM75 MuJoCo twin 6240条仿真演示适配后，4种物体各30次真机共100/120，孪生166/200。图13/14为选定成功/失败案例，不能由视频计数推断成功率。
- §4.6/Table 6/7：A800 前向0.331s排除规划和仿真，PEAR 54.5/217s 不同思考强度；真实两视角95请求中位0.214s，19试验整段52.4s。附录 H 明确单臂四抓持任务、RGB与精度限制。

## 对 wiki 的映射

- [JevBot 独立论文节点](../../wiki/entities/paper-jevbot.md)

# RoboHarness-RL: Agentic Reinforcement Learning for VLM-Based Robot Manipulation

- **类型：** paper
- **作者：** Liyang Li、Mingyu Liu、Xiaoman Li、Zhiyue Zhao、Jin-Chuan Shi、Canyu Zhao、Haokai Zhang、Jinyuan Tian、Linhao Zhong、Hao Chen、Chunhua Shen
- **机构：** 浙江大学（CAD&CG 国家重点实验室）
- **版本：** arXiv:2611.32016v1，2026-11-24
- **链接：** [摘要](https://arxiv.org/abs/2611.32016v1) · [PDF](https://arxiv.org/pdf/2611.32016v1) · [HTML](https://arxiv.org/html/2611.32016v1)
- **项目页：** <https://aim-uofa.github.io/RoboHarness-RL/>；[站点核查](../sites/roboharness-rl.md)
- **代码：** <https://github.com/aim-uofa/RoboHarness-RL>；[源码核查](../repos/roboharness-rl.md)
- **核对范围：** v1 全文 30 页，§1–5、附录 A–F；重点核对教师样本、分层记忆、GRPO 回放训练、评测协议与局限。
- **通读：** 已完成

## 核心摘录与映射

1. §3.2 / 附录 B：有界分层工具历史与读写工具接口支撑多轮执行；教师和学生的描述不同。对 wiki 的映射：[核心原理](../../wiki/entities/paper-roboharness-rl.md#核心原理)。
2. §3.3–3.4 / 附录 C–D：从成功教师示范做 SFT，再从同初始状态组内采样，以回合优势更新逐调用的模型输出。对 wiki 的映射：[核心原理](../../wiki/entities/paper-roboharness-rl.md#核心原理)。
3. §4 / 附录 A、E–F：同底座、同执行框架下评测两个仿真基准，改进与退化并存；没有真机试验。对 wiki 的映射：[实验与结果](../../wiki/entities/paper-roboharness-rl.md#实验与结果)。

# Obs2Act: Co-Evolving Reusable Tools and Task Experience from Structured Execution Feedback

- **论文：** [arXiv:2612.40783v1](https://arxiv.org/abs/2612.40783v1) · [PDF](https://arxiv.org/pdf/2612.40783v1)，2026-12-24。
- **作者：** Weiyao Zhang、Guojin Zhong、Yue Han、Qirong Wen、Yunbo Tao、Shikun Yang、Conghan Yue、Xingsong Ye、Zhineng Chen。
- **机构：** 复旦大学可信具身智能研究院（Institute of Trustworthy Embodied AI, Fudan University）。
- **核对范围：** v1 PDF 11 页，§1–6、图1–5、表1–3、参考文献；未见另附 appendix。检索作者公开项目与代码，未确认 Obs2Act 官方实现；引用的 RPent 是对照框架，不是本项目实现。
- **通读：** 已完成

## 核读要点

- §3.1–3.2：冻结执行模型，以语言指令、实时 RGB-D、触觉/力和本体状态选技能。每子任务留下 `(g,O,D,A,Y)`，分别记录目标、证据测量、解释/决策、工具调用与动作、核验结果。下游只接收此前结构化记录和当前观测。
- §3.3–3.4：回顾模型 GPT-6 Astra 从记录推断根因；重复查询合并工具，错误几何修复工具，上游策略/前置条件写入文本记忆。候选需无运行/接口错误且解故障或降低成本不降成功才可替换。工具输入传感数据与查询，输出机器人坐标及有效性报告；三轮后两库冻结。
- 图4 Flexiv Rizon+D435+内置力传感；GPT-6 Astra low，三任务各5次。RPent 8/15→本方法14/15，USB 0/5→4/5，lemon 5/5不变，breakfast 3/5→5/5。在线平均每次1.83M→1.78M tokens，摊销每成功3.43M→1.91M（−44.3%）；USB 单次反而1.89M→2.64M，因完成力核验而非早停。成功耗时与全试验耗时不可混用。
- 表1 RoboDojo 五任务各3布局，初始5/15→8/15；叠碗和放瓶下降，未替代高频接触反馈。UniVTAC 冻结几何工具跨任务：两次基线批次合并 14/20，本方法8/10；0.91M→0.68M tokens（有效试验含失败）。表2 Qwen3.8 Flash Next 0/5→3/5（仿真，不是真机）。
- 图5 早餐场景扰动中，移动相机后2/5→5/5，移动物体4/5→5/5，各5次。表3 七个离线失败检查点：仅当前画面2/7，Blackboard+当前画面7/7，十图完整历史7/7；92,453 tokens 对582,069（−84.1%），仅当前图86,027；三次覆盖顺序判断3/3对十图3/3且仅当前图0/3。这些是离线 QA 而非在线策略吞吐。
- §5：工具工作在推理回合频率，抓取滑移、动态力调节与手内重定向仍依赖底层快速感知反馈。未发布工具不代表已复现。

[独立知识页](../../wiki/entities/paper-obs2act.md)

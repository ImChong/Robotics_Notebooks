# X-Harness：机器人智能体执行框架的大规模设计研究 / Toward Agentic Robotics: A Large-Scale Study of Harness Design for Robot-Use Agents

- **作者：** Yuxiang Lai、Jike Zhong、Yu-Jhe Li、Lan Wang、Chengzhi Liu、Youbao Tang、Ming Li、Xi Xiao、Xiaofeng Yang、Liang Zhao、Zheda Mai、Ruixi Fan
- **机构：** 谷歌（Google）、埃默里大学、南加州大学、佛罗里达大学、芝加哥大学、加州大学圣塔芭芭拉分校、俄亥俄州立大学、阿拉巴马大学伯明翰分校
- **版本：** arXiv:2611.34778v1；arXiv 记录提交日期 2026-11-25（稿件首页日期 2026-11-26）。
- **原文：** [摘要](https://arxiv.org/abs/2611.34778) · [PDF](https://arxiv.org/pdf/2611.34778v1) · [HTML](https://arxiv.org/html/2611.34778v1)
- **复现状态：** 作者在 PDF 首页和结论指向 [x-as-policies](https://github.com/google-research/x-as-policies)；2026-11-29 未确认公开访问（GitHub 网页、REST API 与 raw 地址均返回 404）。该链接是作者声明的发布位置，不是已核验的代码、日志或复现入口。
- **核对范围：** v1 正文 §1–7，图 1–10、表 1–2，附录基准、运行量与成本、实验协议、示例策略和 YAM 真机补充。未重跑评测。
- **通读：** 已完成

## 方法与证据

- §3 与附录 E：8 个仿真基准、267 个任务、6 个主要云端 VLM、15 个冻结 VLA/WAM 检查点；4,025 个实验条件记录 489,380 次 rollout。训练时选代码和救援策略，留出测试种子；这不是 489,380 次真机操作。
- §4：比较直接关键位姿、语言子目标、3D 工具驱动的代码；考察写代码前的上下文/视觉工具、推理调用时机和代码模板。模板效应随编码能力变化，取决于任务和模型。
- §5–6：带反馈的代码在训练回合修订并做回归筛选，测试时冻结；长程套件用故障触发多轮救援。表 2 的单模型比较以同协议重跑为基线；强基座池化行部分用官方榜单作参考，两组数字不能混作一样的控制实验。
- 附录 J：双臂 YAM 只补充两个任务，双箱记忆包含盲测录制回放；数 LED 舀豆展示实际运行。226 个动作块的协议/验证统计不是 226 次真机任务成功。

- **Wiki：** [X-Harness 独立详情](../../wiki/entities/paper-x-harness.md)

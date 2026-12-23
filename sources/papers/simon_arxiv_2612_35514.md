# Do as SIMON Says: Agentic Self-Improving Motion Synthesis for Humanoid Robots

- **原文：** [arXiv:2612.35514v1](https://arxiv.org/abs/2612.35514v1) · [v1 PDF](https://arxiv.org/pdf/2612.35514v1)
- **作者：** Runpei Dong 与 Xialin He（UIUC、Amazon FAR）、Saurabh Gupta（UIUC）、C. Karen Liu（Stanford University、Amazon FAR），按 v1 首页署名
- **配套资料：** [项目页归档](../sites/simon-agentic-humanoid-project.md) · [官方实现核查](../repos/simon-agent.md)
- **核对日期：** 2026-12-23
- **核对范围：** v1完整35页PDF主文、图表和附录A–K：A仿真与判据、B公开基准、C跟踪器模型与训练/消融、D结构化上下文与并行、E故障诊断、F数据引擎与规划器、G部署接续与编译、H真机协议及六个案例、I重定向消融、J同期工作比较、K命名。已按全文文本及图表内容复核。
- **通读：** 已完成
- **对应节点：** [SIMON](../../wiki/entities/paper-simon-agentic-humanoid.md)

## 关键证据

- 编码代理生成50Hz参考程序而不是逐拍控制电机，将物理回传诊断映射到程序修改；局部日志L和当前最优F、可迁移经验E与技能S分文件维护。
- HERO-S为已预训练冻结跟踪器，基于SONIC式FSQ与世界坐标残差，不能把从空白技能知识开始理解成无预训练。附录C：10帧730维参考经编码成为64维token；930维本体历史，末端和底座残差旁路解码，29关节动作输出。参考和控制50Hz，模拟积分500Hz。
- 1856场景16任务组，704导航、576抓放、576搬箱；4小时/组、每场景最多10次；单会话98.4%，8会话100%；有特权几何与验证器。测试阶段神经Planner另报59.2%总体闭环成功。SIMPLE agent-free89/90；HumanoidDojo 48.3%为48h训练划分探索后冻结程序，在40任务×20随机起点上测；HERO-S仍读仿真根位姿。
- 编译技能生成训练数据，再训练视觉Planner约60万段，实机53/60。另一测试时代理在G1上迭代程序：六任务各10计分，36/60；并非一个统一实时神经策略即插即用。

- 表XIII：Planner以5Hz输入4近期+8历史深度、21次本体历史、文字和可选二维目标掩码；冻结DeFM/Qwen3编码器与323M可训练DiT，10步Euler采样输出75×52。部署附录G的60ms接续通过3帧前缀对齐，24.8ms TensorRT DiT和26.2ms端到端为两个口径。
- 附录E与博客：程序技能和有证据的规则须配合，单传文本在低净空爬行中反而增加试验（811对478）；并行共享原始MuJoCo进程带来故障，实验隔离程序进程恢复，不代表所有并发实现可靠。
- 附录H报告36/60完整任务，同时明确真机暖身、未录像试验、操作者确认等统计；附录I的重定向额外逐段训练跟踪器，12K等步数增益置信区间跨零。

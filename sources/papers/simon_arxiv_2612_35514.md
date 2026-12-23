# Do as SIMON Says: Agentic Self-Improving Motion Synthesis for Humanoid Robots

- **原文：** [arXiv:2612.35514v1](https://arxiv.org/abs/2612.35514) · [PDF](https://arxiv.org/pdf/2612.35514)
- **作者：** Runpei Dong、Xialin He、Saurabh Gupta、C. Karen Liu（UIUC、Amazon FAR、Stanford University）
- **核对日期：** 2026-12-23
- **核对范围：** 已下载v1完整PDF并提取正文；核对引言、方法、主要实验、表I–V、图7–9、附录A/B/C/I/H等关键协议、I/O架构及局限。详细附录D–G尚未逐条复核，不能宣称全文通读。
- **通读：** 未完成
- **对应节点：** [SIMON](../../wiki/entities/paper-simon-agentic-humanoid.md)

## 关键证据

- 编码代理生成50Hz参考程序而不是逐拍控制电机，将物理回传诊断映射到程序修改；局部日志L和当前最优F、可迁移经验E与技能S分文件维护。
- HERO-S为已预训练冻结跟踪器，基于SONIC式FSQ与世界坐标残差，不能把从空白技能知识开始理解成无预训练。附录C：10帧730维参考经编码成为64维token；930维本体历史，末端和底座残差旁路解码，29关节动作输出。参考和控制50Hz，模拟积分500Hz。
- 1856场景16任务组，704导航、576抓放、576搬箱；4小时/组、每场景最多10次；单会话98.4%，8会话100%；有特权几何与验证器。测试阶段神经Planner另报59.2%总体闭环成功。SIMPLE agent-free89/90；HumanoidDojo 48.3%为48h训练划分探索后冻结程序，在40任务×20随机起点上测；HERO-S仍读仿真根位姿。
- 编译技能生成训练数据，再训练视觉Planner约60万段，实机53/60。另一测试时代理在G1上迭代程序：六任务各10计分，36/60；并非一个统一实时神经策略即插即用。

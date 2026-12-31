# LiveRUA: Towards Real-Time, Physically Interactive Robot-Use Agents

- **类型：** paper
- **原文：** [arXiv:2612.34811v1](https://arxiv.org/abs/2612.34811v1) · [PDF](https://arxiv.org/pdf/2612.34811v1)
- **项目页：** https://boss-server-ops.github.io/LiveRUA-Page/
- **代码：** https://github.com/boss-server-ops/LiveRUA
- **核对范围：** v1正文 §1–6、表1–5、附录 A.1–A.4 表6–12（PDF 14 页）；官方代码、模型入口和文档
- **通读：** 已完成

作者 Yixiang Zhu、Chenxi Xu、Jiangtao Xu、Yusong Hu、Xinyu Chen；HKUST（广州）、OneRobotics。§3 三环：冻结规划器按需调用，JoyAI-VL 8B 监控器读8帧历史和执行遥测，20–30Hz harness 执行。0.99% 指 87.3M/8.85B 可训练参数比例，不是误报率。视觉塔和 projector 冻结，32训练任务1,883 clips，监控语法包含 silence/speak/preempt。当收到抢占触发，舍弃旧队列、锁夹爪、5-step约200ms soft-settle，保留程序变量重新规划。

表3/附录 A：27B 任务位移65/120，目标切换67/120；Binary-Stop+Fwd 分别45/120、46/120。32 seen 和8 unseen 分开，后者位移两者均10/24。0/7,911 为两种规划器合计监控步误停数；RoboDojo 24/3427整体误停，静态单独1.72%，底座任务成功约11.9%。真机90/90抢占、60/60不掉落/溢洒，0/90误停，不是完整任务成功率。156.8–229ms 从语句可用至制动派发，之后约200ms，另有视觉2Hz轮询最多500ms及语音处理；并非157ms物理停住。慢漂0.045/0.08m/s召回仅12.5%/0%。原始16kHz分支离线，硬件用ASR。附录表10给出配对检验与聚类CI；不能把无误报当绝对安全。

- **对 wiki 的映射：** [LiveRUA](../../wiki/entities/paper-live-rua.md)

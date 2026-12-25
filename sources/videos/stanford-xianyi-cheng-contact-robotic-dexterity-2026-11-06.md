# Xianyi Cheng：Contact: The Problem and the Path to Robotic Dexterity

- **类型：** Stanford Robotics Seminar ENGR319 学术讲座与问答。
- **讲者：** Xianyi Cheng，杜克大学 Robot Dexterity Lab（DexLab）助理教授。
- **活动：** 2026-11-06，15:00–16:00（太平洋时间），Stanford Skilling Auditorium；录像由 Stanford Online 于 2026-12-23 发布，时长 70:56（含问答）。
- **一手来源：** [Stanford Robotics Center 活动页](https://src.stanford.edu/src-events/bot4nbr3a8ykux3lkkyvea47c9dmt0-3r4ac-jymyn-yef4t-34mft-2m575-r7k3h-6lyd5-9wygr-5rsgw-ebgam-j6f9n-etrwc-4hkjc-r895c-b9rnj-c95ky-ghdmp-fdhe3-d85sj) · [官方录像](https://www.youtube.com/watch?v=zWkOAev1W7w) · [讲者主页](https://xianyicheng.github.io/) · [DexLab 出版物](https://robotdexteritylab.com/publications/)。
- **核对范围：** 读取 Stanford Online 原始录像的完整英文自动字幕（00:10–1:10:49，含四部分正文和问答，播放器时长 4256 秒），对照主办方讲座摘要、讲者和实验室官方资料；用 [Any-ttach 官方项目页](https://any-ttach.github.io/)、[CEER2 原始论文身份](https://arxiv.org/abs/2609.38709) 和实验室出版物目录校正自动字幕中的专名。未找到独立幻灯片；未逐帧审读图表、未读取此处仅作导航的其他论文全文，不将自动字幕的数值或新项目演示扩展成论文级实验结论。不转存字幕。
- **通读：** 已完成

## 讲座时间定位（意译）

| 时间 | 核心观点 |
| --- | --- |
| [00:28–06:43](https://www.youtube.com/watch?v=zWkOAev1W7w&t=28s) | 接触改变物体的动力学；模式变化产生离散切换，几何和摩擦的不确定性会导致小位姿误差变成完全不同的控制问题。 |
| [06:48–19:31](https://www.youtube.com/watch?v=zWkOAev1W7w&t=408s) | 接触把配置空间切分成低维流形；固定模式在给定点接触和多面体摩擦模型下可形成局部凸速度、力约束。用非穿透半空间的交与面枚举可行模式，而非在全空间盲采样；讲者强调模式枚举随接触点数多项式增长、随有效自由度指数增长，二维准静态特定规划变体具有概率完备性。 |
| [19:57–31:00](https://www.youtube.com/watch?v=zWkOAev1W7w&t=1197s) | 展示薄物抓取、书架取物、环境辅助转动、手内换接触。模型误差、网格碰撞点跳变、搜索复杂度和手部运动学仍困难。神经接触原语尝试直接学习局部接触约束，可与点接触模型混用，仍在研究。用抓取前、抓取、抓取后三段及人类演示引导力闭合优化，再练习工具使用技能。 |
| [31:03–38:55](https://www.youtube.com/watch?v=zWkOAev1W7w&t=1863s) | 通过机械柔顺、阻抗/导纳、混合力速度控制处理接触方向上的不确定性；从规划出的约束选择力控方向。仿真 RL 后在真机开启指级柔顺，让人修正失误手指、其余手指继续策略，采集力和成功示范微调力条件策略。讲者只口述少量分钟级干预可改善表现，未给出统一数值。 |
| [39:01–46:36](https://www.youtube.com/watch?v=zWkOAev1W7w&t=2341s) | 人形固定全身位置跟踪器上增加残差柔顺策略，可组合多方向末端刚度与根部阻尼、抗扰和随力模式；展示书写、协作搬运。讲者将近似柔顺、跨任务共享参数和只依靠本体感知视为有潜力的经验观察，并非普遍定理。 |
| [46:44–54:31](https://www.youtube.com/watch?v=zWkOAev1W7w&t=2804s) | 外在灵巧性利用环境、重力和工具，避免将全部复杂度塞进手。Any-ttach 的被动换装接口复用夹爪自由度；讲座中展示的一些动作依靠规划、示范回放，讲者明确不是完全自主。后续项目网站与当场陈述应分开看。 |
| [54:34–1:00:49](https://www.youtube.com/watch?v=zWkOAev1W7w&t=3274s) | 接触也能主动收缩状态不确定性：托盘收敛定向、柔顺插装、反馈 funnel。稳定放置可借助受约束势能局部极小，逃逸能量可衡量物体离开配置所需的能量余量；不能将所有接触鲁棒性简化成一个重力指标。 |
| [1:01:13–1:10:49](https://www.youtube.com/watch?v=zWkOAev1W7w&t=3673s) | 问答：LLM 可辅助构造工具任务的 wrench 训练分布；演示接触规划预计算需数秒至约一分钟，不能作为实时环；高度可变形的布/绳不适用该接触枚举方法，端到端学习可能更合适。脆弱物体需额外限制力，可用安全力区余量；低摩擦收窄可行力空间。以接触模式序列抽象工具使用仍属研究。 |

## 研究身份对照

- 接触枚举与准静态规划：[Contact Mode Guided Sampling-Based Planning for Quasistatic Dexterous Manipulation in 2D](https://arxiv.org/abs/2011.01454)，及 DexLab 出版物所列 HiDex、3D quasidynamic 规划；不同作品不共享一个实验协议。
- 方向可调末端/根部柔顺：[CEER2](https://arxiv.org/abs/2609.38709)。
- 快速末端装置交换：[Any-ttach](https://any-ttach.github.io/)，出版物目录对应 [2605.30569](https://arxiv.org/abs/2605.30569)；不是自动字幕误写的 AnyTouch 触觉模型。官网有机械结构及技能视频；与整场讲座无统一可运行代码、权重、基准或部署入口。
- 鲁棒性综述：[Robustness of Robotic Manipulation: Foundations and Frontiers](https://arxiv.org/abs/2606.31494)；能量余量研究见实验室出版物列表 2024 年条目。

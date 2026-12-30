# HomeBody: A Humanoid That Explores, Remembers, and Acts on Its Own

- **类型：** paper
- **论文：** [arXiv:2612.36163v1](https://arxiv.org/abs/2612.36163v1)，[全文 HTML](https://arxiv.org/html/2612.36163v1)，[PDF](https://arxiv.org/pdf/2612.36163v1)
- **日期：** 2026-12-22（项目先于 2026 年 9 月公布）
- **作者：** Gio Huh、Cayden Gu、Takara E. Truong、Justin Gu、C. Karen Liu、Guy Tevet（后二人共同指导）
- **机构：** 斯坦福大学（Stanford University）、加州理工学院（Caltech）
- **项目页：** <https://tml.stanford.edu/homebody/>
- **代码：** <https://github.com/Stanford-TML/homebody>
- **核对范围：** 2026-12-30 阅读 arXiv v1 HTML 摘要、正文 I–VI、式(1)、Figure 1–14 图注、Table I–VI、附录 A–E 全部实质章节；PDF 14 页（38,290,499 bytes）可访问并对照实验表及附录文本。未逐一追读 53 条参考文献，也未逐帧审阅演示视频与图像像素细节。另查最新项目站和仓库固定提交。
- **通读：** 已完成
- **映射：** [HomeBody](../../wiki/entities/paper-homebody.md)；历史项目发布见 [旧归档](homebody_tml_stanford_2026.md)。

## 方法与工程接口

三阶段：探索时以 ego 视角、LiDAR 占据地图与当前机器人位置让 VLM 选择下一个位置并判断何时覆盖足够；采集 0.5× iPhone、LiDAR/惯性 SLAM、机器人姿态和关节。重建时 GPT-6 Astra coding agent 先拟合尺度与布局，再据视觉建物体，按真实帧和点云对照优化，输出碰撞几何、地图及语义记忆。正文 §III-B 明确使用 Isaac Lab、Blender、MuJoCo，早期项目页描述 Isaac Sim，最终发布 SIM 执行使用 MuJoCo。

部署：静态语义记忆关联物体描述与空间位置，视觉关键帧存图像、描述、拍摄位置及朝向；检索近位姿视图。Eq.(1) VLM 输入用户指令 r、地图 m_t、实时 ego RGB-D/局部俯视/位姿/手状态 o_t、场景及执行历史 h_t、技能集合 S，输出技能 s_t 及参数 p_t，单步执行→反馈→重规划。并非 VLM 在 250Hz 输出关节命令；AMO 负责平衡与速度跟踪，项目页 50Hz；臂手 250Hz。

五项论文技能：导航地图位置和朝向；抓取使用视觉点、手别与深度分割→三维抓取→样条 IK、碰撞检查及有界再尝试；放置从局部顶视点和释放高度得到躯干系三维目标，未达可达性要求不松手；开抽屉及抽屉内抓取结合视觉、臂与走动。公开默认 registry 只有 navigate/pick/place、REAL 增加 remember/recall，未见抽屉相关注册入口，不应宣称完整演示均可直接跑。

## 评测口径与复算

- §IV-A：MuJoCo 的 25 个三物体任务、20 个 BEHAVIOR-1K 场景、74 类对象；从仿真初始化地图和记忆以独立考察执行（不是自主重建联合评测）；每回合最多75 次 VLM 决策。全三物体到目的位置才算成功，部分进度按75 次交付计算。Opus 5.5 消融中地图和语义记忆俱备 19/25=76%，去掉其一或二者 ≤3/25=12%，15/25 只在 full 成功；16.7 次平均工具调用，较缺失条件减少至少40%。
- Table I：模型比较不是上一消融同一次运行，Opus 5.5 成功18/25=72%、进度65/75=86.7%。Astra high 18/25=72%、67/75=89.3%，估计 $3.75/次、12.6s/有效决策、14.48 次工具调用；xhigh 21/25=84%、69/75=92.0%，$3.95、35.0s、14.36 次。Fable5.2 high 72%/86.7%、$8.71、27.9s；max 80%/90.7%、$29.23、353.1s。Sonnet 56%/78.7%、$2.44、10.8s；Luna 32%/62.7%、$0.18、28.8s；Terra 48%/74.7%、$1.15、20.7s。Qwen3.5 4/9/122/397B 进度26.7/42.7/56.0/66.7%，成功4/20/16/40%。预算/时延均为作者当次测试，不是当前报价或实际整任务时长。
- Table V/VI 逐行 25 项复算：Astra/Fable/Opus 各18 项全完成，交付67/65/65，正好对应 Table I 的 high/high/Opus 口径；非最高思考版本。没有把 §IV-A 的 76% 与 Table I 的72% 混为一轮。
- Table II：Ψ0 训练厨房，LocoPick 30 起始状态（Ψ0 ID）HomeBody 21/30 vs Ψ0 18/30；OOD 为同一房间新物体、10 新任务×3 起始状态，每项三交付，HomeBody 11/30 成功、69/90 交付，VLM+Ψ0 0/30、1/90。基线含 VLM 高层子任务与 System 1.5 仿真进度监控；不是跨所有房间/所有 VLA 排名。
- Table III：Pick 36/39 sim、18/21 real；Place 38/39 sim、18/21 real；sim13种物体×3、真机7种×3。Pick 要求离桌并连续保持5s；Place 从在手开始，最终静止且中心在盘边内；两项独立，不能将两项各85.7%当作长任务SR。导航20目标实际与数字孪生，位置中位误差17.3/12.1cm、航向2.85°/3.68°；真机动捕作为GT。
- Table IV：同厨房，独立留出 LiDAR 扫描基于地板和周边配准，五区域（两台面、两柜面、一墙面）均匀平均点到最近重建面距离，完整6.5cm、去 SLAM 28.0cm、去广角32.2cm、两者都去82.2cm；分别为4.31、4.95、12.65倍。不是全场景 Chamfer，也不是抓取定位毫米级精度。
- §IV-F 真机演示取药、四次连续取放整理、跨房间搬运、会议送咖啡、3D打印件，不报告整任务多次成功率；单技能成功≠全任务成功。

## 附录和边界

A：iPhone 仅探索，部署 D435i 为主，单 RTX4090 笔记本，经 Ethernet 接 G1，远程 VLM。B：25 任务含家庭、办公室、教室与酒店；74 类对象。C：手持视频重建尺寸失真，自采 SLAM 辅助。D：技能模块约定输入、prepare/execute、所需 Robot 指令、结果码；记录每次调用及反馈。E：真机 Pick/Place 分开评估7物体21次。推理期间机器人停顿；长时间手指电机过热，技能工作空间有限，重建成本。开源 vanilla SuperOdometry 与实验内部版本不同；当前仅发布 src_kitchen 场景，论文25任务/20场景基准文件未见，不能等同完整复现。

## 对 wiki 的映射

- [HomeBody](../../wiki/entities/paper-homebody.md) — 正式论文实验、技能和开放范围。
- [Loco-Manipulation](../../wiki/tasks/loco-manipulation.md) — 人形任务编排与导航精度。

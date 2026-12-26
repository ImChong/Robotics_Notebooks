# SteerWBC: Precise and Steerable Whole-Body Control for Humanoids

- **论文：** [arXiv:2612.40660v1](https://arxiv.org/abs/2612.40660v1) · [PDF](https://arxiv.org/pdf/2612.40660v1)
- **作者：** Jingze Zhang、Ziyu Meng、Dianyi Yang、Min Yang、Haoyu Shao、Xianhao Wang、Zimeng Yuan、Song-Chun Zhu、Baoxiong Jia、Siyuan Huang
- **机构：** 北京大学、北京通用人工智能研究院（BIGAI）通用人工智能国家重点实验室、山东大学、北京理工大学、中国科学技术大学、北京航空航天大学、清华大学
- **项目页：** <https://steerwbc.github.io/>
- **通读：** 已完成
- **核对范围：** arXiv v1 8 页完整正文 I–V、图 1–7、表 I–VIII、公式 (1)–(2)、41 条参考文献；无独立附录。PDF SHA256 efb781f8e7b51a9a22deb35c65ce0befa8ef8a2d2e6da2ad5f93fea39cc8e3ca。项目页与浏览器端真实推理文件另见官网归档。
- **核验日期：** 2026-12-25

## 核读要点

- 稀疏六关键点接口（骨盆、头顶、左右腕、左右踝）；八种论文命令模式。以落地航向坐标表达目标与当前位姿误差；按 mask 区分精确目标、支撑身体的粗引导及释放的未指令手臂，非全身参考模仿。直接非对称 PPO；两路 critic 分别估计跟踪/正则回报，GAE 合并。公式 (1) 的腕位置核显示平方误差指数，正文另写通用 exp(-e/σ)，精确训练代码未公开，不能据正文恢复完整实现。
- 90.9h 训练语料 = 76.8h 动捕经物理重放 + 14.1h 仿真行走；80:20 是训练采样比例，不等同于小时数比例。独立动作族测试 1,383 条约 9.8h；不含高速跑、舞蹈和杂技。50 Hz 策略、200 Hz 物理、29 关节目标。
- 表 III 匹配双腕 7.22mm vs ScaleBFM-XL 49.89mm；原生接口六点 7.02mm vs Anchor 1 global 20.01mm；成功定义为任何命令点超出 0.4m 或 1.2rad 连续五帧即失败，不是精确抓取成功。表 IV EgoDex 指令超出身体可达范围时仍有 25.60/14.92mm 误差；表 V 358 SIMPLE 回放任务总体 88.8%；表 VI 固定 GR00T N1.7 checkpoint 与 50 初始条件/任务/控制器，86.7% 仿真闭环；表 VII G1 动捕条件下开放环 53/60，闭环 41/60。实际回放误差 11.1–15.9mm；需外部位姿定位、夹爪标定。
- 表 VIII 不输入 heading-frame error 时腕均误差 7.06→11.36mm；同参数量 masked MLP 7.69mm，不能把全部提升归于 Transformer。论文注明拟投 IEEE，不是已录用证明。

对应 [SteerWBC 节点](../../wiki/entities/paper-steerwbc.md) 与 [官网和浏览器推理](../sites/steerwbc.md)。

2026-12-27 复核：最新仍为 v1，重新下载 8 页 PDF SHA256 与 12-25 核读记录完全相同。官网新增主研究仓链接，完整训练/部署尚未开放；推理包的模型与核心控制器未变，见[官网复核](../sites/steerwbc.md)。

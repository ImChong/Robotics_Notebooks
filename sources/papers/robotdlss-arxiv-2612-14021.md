# RobotDLSS: Sim-to-Real Rendering from Reference Images

- **论文：** [arXiv:2612.14021v2](https://arxiv.org/abs/2612.14021v2) · [PDF](https://arxiv.org/pdf/2612.14021v2)，2026-12-10。
- **作者：** Xinyu Zhang、Tobias Jülg、Naman Shah、Max Argus、Jason Lee、Winson Han、Sumeet Batra、Rohun Tripathi、Jiafei Duan、Dieter Fox。
- **机构：** 艾伦人工智能研究所（AI2）、纽伦堡理工大学（University of Technology Nuremberg）、斯坦福大学、新加坡国立大学。
- **核对范围：** v2 PDF 25 页，正文 §1–5、表1–3、图1–9、LLM usage statement、参考文献及补充 A–E（表 A1–A8、图 A1–A5）；官方主页、当前公开推理源码、文档、模型卡及数据卡资源核查见关联归档。不宣称执行 GPU 推理或复验真机。
- **通读：** 已完成
- **项目：** [RobotDLSS](https://allenai.github.io/RobotDLSS/)；[项目及资源归档](../sites/robotdlss.md)。
- **代码：** [官方推理仓固定提交](https://github.com/allenai/RobotDLSS/tree/d0236dcd911db043ea2770373d5398d220abeaff)；许可 pending，公开可读不代表自由开源。
- **权重、数据：** [模型](https://huggingface.co/allenai/RobotDLSS) · [RobotDLSS-MolmoSpaces](https://huggingface.co/datasets/allenai/RobotDLSS-MolmoSpaces)。

## 核读要点

- §3：源 RGB 与可选深度/法线/实例图/相机参数提供几何；参考照片提供外观。16×16 patch，DINOv3-L/16、18层1024维16头交替注意力（视内、视间、参考交叉）；内容相似度外增加射线和实例关联分数。FLUX.2-klein 4B 冻结主体/VAE、rank64 LoRA 加 token-wise AdaLN；固定噪声一次生成，锚帧与前帧流式读回。附录 A backbone 约1.1B，新增 head 参数176M；两阶段训练 L1/LPIPS 与时间差监督。
- 训练数据约47k场景、109M帧、51数据集，真实/仿真等概率采样并非各自原始帧数量相等；仿真双渲染器共用几何、真实图像 SAM 2+MoGe-2 做仿真化、参考与目标联合重着色，迫使网络读取参考。8×B200、batch64；模型卡5,600 B200 GPU小时为研发总量（含废弃版本和消融），非最终单模型预算。
- 表2 真实静止、运动、多样机器人 PSNR 22.03/15.46/17.76 dB；未见仿真28.25；H100 448×256、batch1、预热后14.5FPS。并非所有时间一致性指标优于视频模型。A8 无参考比8参考的仿真 PSNR差13.68 dB，错误场景差17.04；A7 去模拟对图使实例绑定降低47.6个百分点。
- 表3/A4 Franka FR3 三项任务，每项1000条相同仿真示范；DP 平均17/44/61%、π0.5 36/65/80%（RT/纹理随机/RobotDLSS）；堆叠分别30次、翻转/旋转16次，π0.5堆叠23/30 vs12/30；真机另做本体信号及夹爪时序/运控匹配，所有视觉对照共享，不能把视觉重渲染当成全部动力学迁移方案。
- MolmoBot 30组配对：14/30→19/30；同成功12、仅新7、仅旧2、均失败9。精确双侧 McNemar 2×(1+9+36)/512=0.1796875，与数据卡 p=0.18一致，不显著。合成4D轨迹非真实演示。
- SIMPLER：9任务、37任务-策略对、每观察方式2184回合；人工匹配→RobotDLSS 偏差−11.2→−3.4pp、MAE12.5→9.5pp、MMRV5.2→4.5pp、Pearson r0.74→0.82；后者相关性平均按任务计算，非全部对直接合并。物理不被替换。
- 补充 E：背景漂移、参考差异导致对象外观不服从、全模型不适合大规模在线 RL 渲染预算。蒸馏模型为后续官方发布，论文表2不可与其512正方形逐帧协议混用。

[独立知识页](../../wiki/entities/paper-robotdlss.md)

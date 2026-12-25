# Versal: Generalizable, Language-Steerable Control Across Every Robot

- **类型：** technical report
- **原文：** https://latentversetech.com/assets/docs/versal_technical_report.pdf
- **官方博客：** https://latentversetech.com/blog/versal.html
- **代码：** https://github.com/LatentVerseTech/Versal
- **机构：** 潜界科技（LatentVerse）；报告署名 LatentVerse Team。
- **日期：** December 2026
- **作者：** Jianke Zhang、Gu Zhang、Ye Wang、Jinlong Wu（共同贡献）、Zhen Wei、Xiangbin Wei、Boyan Xing、Pengzhen Ma、Yongkun Yang、Yuzheng Chen、Zixuan Hu、Yucheng Hu（后三位通讯），另列11位贡献者。
- **核对范围：** 官方25页PDF，正文 §1–5、图1–18、表1–5、63条参考文献、附录 A/B.1–B.5/C（图19–21的42场景目录）；官方博客、API公开说明、官方训练/推理源码和 HF 文件元数据另见来源档案。
- **通读：** 已完成

## 核心归纳

1. §2.2 / App.A：21,445.7小时清洗后的公开独立轨迹，包含仿真和真实数据；同轨迹不同粒度描述只记一次。视频状态硬同步 lag=1，URDF投影PnP与人工确认指尖TCP、旋转方向校准，原子clip细粗描述来自专有多模态标注模型（不等于所有处理代码/语料已开放），去停顿与采集习惯，按q99相邻位移0.015–0.025m/step统一速度；原始采样15–62Hz，不等于部署单一频率。
2. §2.2.2 / App.B：4B、9B Qwen3.5-VL（24 Gated DeltaNet +8 full attention）与32层 AdaLN 动作专家；16B 用BAGEL理解/生成专家、冻结FLUX VAE、动作专家，先世界模型预训练再联合视觉动作。单次Dorsal纯噪声VAE1条件；训练专用VAEtgt对后续遮蔽，部署删除，非视频多步先生成再控制；可选独立图像生成另一路。当前三视角RGB+固定子任务起点图像+文字+标定+20D未归一化本体（右后左），H50×38双坐标动作，无原生关节。动作两组全局q01/q99，夹爪单独0–1；10 Euler，默认CFG4，10%语言drop。坐标以当前冻结相机系和查询TCP为参考，不是逐步累积增量。
3. §3.1–3.3：Versal-9B真实22任务每机器人每任务10次，YAM已见92.7%，未见Tianji50.9%、LimX54.1%（等权52.5%）；其他 Astribot S1/Moz1 定性。VersalScope 3具身1800试验（三种双臂本体，ARX1080/Franka360/Tianji360）；ARX总16.1% SR（OOD9.3%），Franka8.9%、Tianji7.5%，并非高绝对成功率；五开源基线专用RoboDojo训练，关节接口两种不能迁移。4B四个精细任务10 SFT+40纠正，1000更新、平均14.8分钟有效动作（非训练墙钟），0→38.8→91.3%，pi0.5 53.8%。每设置每任务20次。
4. §3.4–3.5：Astra + Versal 的 YAM桌面整理208→131秒；原RoboDojo 126满回合45→51成功，时间205→146.6秒，VLM调用40.3→25.3；自动DAgger/重置持续改进为潜在扩展，非已证无限进化。三任务两种抓点/动作指令共30试验93.3% vs Poke53.3%、Dream46.7%；六语言各60次，英语91.7%、中文88.3%、日语86.7%、混合90%、俄语81.7%、葡语73.3%。双frame co-training，YAM测试执行head分支90% pick/45%笔交接，wrist分支90%/75%，非每个任务通用保证。
5. Table1：RTX PRO6000、20次匹配试验+2 warmups，10步Euler，guidance4：4B74.02ms（30.40×相对原eager 2250.14ms），9B89.21ms，16B283.25ms（13.49×对CPU VAE eager）。无CFG4B58.13ms/17.2 chunks/s，非机械臂控制tick。4B/9B Flash 与16B Standard不同优化；真实硬件/网络/安全控制未被该计时覆盖。

- **映射：** [Versal](../../wiki/entities/paper-versal.md)。

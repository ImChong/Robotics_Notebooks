# Speak, Plan, Switch: A Benchmark and Interactive Agent Harness for Acting on Evolving User Intent

- **论文：** [arXiv:2612.37610v2](https://arxiv.org/abs/2612.37610v2) · [PDF](https://arxiv.org/pdf/2612.37610v2)，2026-12-23 修订。
- **作者：** Geyi Fan、Yuji Wang、Yi Su、Tong Zhang、Shilin Ma、Mu Lin、Peilang Zou、Yansong Tang。
- **机构：** 清华大学深圳国际研究生院（Tsinghua Shenzhen International Graduate School）。
- **核对范围：** v2 PDF 11 页正文 §§1–5、图1–6、表1–5、参考文献全部核读；§3.2、§3.3、§4.1、§4.2、§4.4 所引用 appendix 未附在 PDF、HTML 或 arXiv TeX 包（main.tex、sec/0–5、表1–5，无附录文件）。官方项目页另展示真机语音评分，仍缺完整评测规则、训练数据与鲁棒性附录。
- **通读：** 未完成
- **项目：** [Talk2Switch/SHINE](https://geyi-fan.github.io/Talk2Switch/) · [项目资源归档](../sites/talk2switch.md)。

## 核读要点

- LIBERO-Goal-Switch 10 源任务、308 配置、1540 回合、14 个任务阶段，六类别 DR/IHR/SP/OR/FR/OC，Target SR 只看终点目标，Instr. SR 还要求全部过程约束成立；Macro 与按全回合比例不同。Audio-Switch 370 cases、610 WAV、930 registered trials；七类交互指标外另评问答。
- SHINE 分离当前、暂停与等待任务；版本化任务管理拒绝过期规划。Wording、Planning、Verification、Recovery 四个角色均 Qwen3.8-27B；Qwen Omni 语音交互。场景记忆区分起始/中断/当前记录，Reference Binder 解析实体、点类型和时间来源。VLA 以当前观测、完整任务与接地后的子目标预测动作块，规则检查夹爪、关系和稳定性，必要时补观测/有界恢复。
- 数据：State-aware Router 选择 Rule Teacher / Memory Bridge / 冻结 VLA，独立自动验收加人工视频审阅；失败回馈给 collector 改代码/路由，通过触发样例、过去成功和新场景验证后采用。616 base +128 hard demos（Base π0.5 指令 SR≤40% 的64配置）；30k steps，LIBERO:revision=1:3。收集阶段 VLA 冻结，执行阶段 VLA 微调。
- 表1 π0.5 direct vs SHINE Hard-Aug Instr. SR 9.74→73.57%，Target 18.64→81.43%，Macro 21.03→70.78%；顺序组合仅33.33%。表3 full73.57 vs 通用单 agent62.21（控制/预算等非严格单轴），raw history64.42、generic planner59.74、generic visual judge54.22、no recovery70.78。表4 SmolVLA full task51.88 +子目标56.96 +坐标60.39；去 Hard-Aug 59.22。
- 表2 ASR+Agent 已有 oracle 坐标/阶段完成反馈，SHINE 自己定位与核验；七类交互平均提升41.19pp。Goal Revision 对直接 ASR Instr 68.33→88.33，Target 90.83→88.33，成功并非所有轴都提升。独立 LIBERO-Plus-Switch overall Instr. SR 61.25%，完整鲁棒性协议待附录。
- 表5 真机 Franka Research 3，100 基础示范供两方法微调；SHINE 另120条切换示范。仅文本修订、每类20次每方法120次，总240，macro Target30.8→65.8、Instr24.2→60.0，FR35%/OC30%仍难；设计与数据收益不隔离。真实语音详见项目页，不冒充缺失论文附录。
- 结论：缺乏严格截止时间和更细中间约束评测；尚未核实开源代码、策略或 benchmark 数据。

[独立知识页](../../wiki/entities/paper-talk2switch.md)

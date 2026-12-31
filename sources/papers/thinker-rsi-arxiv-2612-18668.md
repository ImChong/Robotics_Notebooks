# Thinker-RSI: A Self-Improving Agentic Harness for Humanoid Robot

- **作者与团队：** Thinker Team，优必选科技（UBTECH）。贡献者表核心作者：Xiongwei Zhao、Zihao Mao、Jiyuan Wang、Peng Gao、Yiming Wang；作者 Daqin Luo、Chen Liao、Wenhao Li、Xiao Ren；项目负责人 Baiyu Pan；顾问 Jichao Jiao、Yu Zheng。
- **原文：** [版本记录](https://arxiv.org/abs/2612.18668) · [最新 v4 PDF](https://arxiv.org/pdf/2612.18668v4) · [优必选项目页](https://thinkercosmos.ubtrobot.com/thinker-rsi/)。v1 2026-12-11、v2 12-14、v3 12-15、v4 12-21。
- **通读：** 已完成
- **核对范围：** 2026-12-31 CST，v4 完整30页 PDF（正文 §1–5、式1–10、图1–19、表1–14、贡献者及参考文献；无单列附录）。项目页全文可读，核查 GitHub 预留仓 README 未开放实现；未执行论文仿真、模型训练或真机。
- **对应节点：** [Thinker-RSI](../../wiki/entities/paper-thinker-rsi.md)。

## 方法与数据口径

S2 GPT-6-Astra 在评审点解释任务并选 S1 提议、前缀长度；S0 实际执行、反馈，A2V RGB-D 预测不是实际观测。HMR 记录任务规则、一般规则、验证成功的子任务片段及出处；至少两个开发布局且支持多于反驳，无未解分歧后接受新策略；跨至少两个任务再作为一般规则；变化需重验证且评测批次冻结记忆。VLA 训练仅用经物理成功检查和二阶差分动作平滑筛选的恢复样本及现有示范；WAM 可学成功/失败时序对齐的实测动作与后续观察。候选 checkpoint 只有分量指标与闭环成功率均上升才部署，闭环固定另一个模块。Whole-Body VLA latent decoder→SONIC；几何约束 ARDY→GMR→臂 IK 精修→限位/静止端点→SONIC，腰腿不随 arm IK 接管；全身 Harness RSI 固定生成器、tracker 和政策权重，优化编排及具身响应经验。

## 实验复核

| 表 | 实际结果与约束 |
|---|---|
| 1 | RoboDojo 10×10，S1+S0 25/100、S2+S0 13/100、S2+S1+S0 VLA 29/100、RGB 33/100、RGB-D 45/100。S2 高推理，60 calls 与任务时间预算。成功回合 token/call 单列。 |
| 2 | 两任务各10，布局分隔采集/ckpt验证/测试，12→16→18/20（RGB-D→+Harness→+Policy），其中倒球5→7→9，叠碗7→9→9。1.40→0.58M token（按四舍五入表值-58.57%）、27.42→21 calls（-23.41%）为成功回合均值。 |
| 3–4 | RoboColiseum 5×10，VLA审查7/50→RGB16/50；过程28.0→44.13%，重试取较高者48.53%（仍16/50）。不隔离 Harness 因果。 |
| 5–6 | DexJoCo 六任务每配置60次，Franka Panda+Allegro，MuJoCo rand_full 固定计动力学，VLA审查33/60、RGB39/60；同三条24步候选、S2 可审批执行前缀，仿真暂停推理，60 calls 后直控终止或回退异步VLA。成功任务宏均值token0.86→2.15M，calls23.2→30.9。HMR 从已知21失败派生，锁定规则重试恢复7/21或加 drift review 13/21，固定权重，非新失败分布评测。 |
| 7 | Walker C1 SONIC–MuJoCo 六条件=3骨盆下降目标×2 yaw，各5配对扰动并复用1条参考；生成+精修腕位置参考0.01cm/执行3.41cm，生成only34.79/36.33cm，全身IK0.06/2.11cm；旋转15.82/49.12/11.03°；骨盆下降误差1.84 vs7.71cm（全身IK）。3秒hold 0.22/0.30cm。参考与实测均值不能相减当tracking误差。 |
| 8–9 | SIMPLE 10/10、6/10、6/10，显示均值73.3%；其他基线把 L0–2 均值百分比向上取整为k/10。另5次开发试验 XMovePick 5/5、搬箱3/5（前两次失败后成功三次），不是同一协议。Walker C1真机累积任务各10回合9、9、7、2成功；完整任务仅20%。 |
| 10–12 | C1真机 T1/T2/T3 各20/20/10，VLA3/50→S2协调22/50（其中12首试、10回合内恢复），操作者重置失败场景，控制接口离线审查。首末开发迭代三任务token100→20、400→90、1000→130千，calls82→17、230→101、350→99，分钟30→5、50→9、85→20。最常见失败下身不稳约50%。 |
| 13–14 | Cruzr S2轮式双臂初始持物、导航、入治具、释放撤离，17/20成功；首末开发迭代≈10M→400k token（96%）、355→60 calls（83%）、60→7min（88%）。未声称统一机器人模型或冻结条件跨任务性能。 |

论文没有公布独立训练脚本/环境/检查点或每回合原始数据，所有实测指标为作者报告。官方 README 预留页非开源实现。所称递归不等价于改进流程的持续收益已独立得到隔离验证。

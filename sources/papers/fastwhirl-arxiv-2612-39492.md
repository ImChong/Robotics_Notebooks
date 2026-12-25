# FastWhirl: Accelerating and Stabilizing Policy Learning for In-Hand Manipulation

- **作者：** Jiaju Yin、Ke Zhang（共同一作）、Jie Tan、Lixin Xu、Renjing Xu
- **机构：** 香港科技大学（广州）（HKUST Guangzhou）、BrainCo
- **原文：** <https://arxiv.org/abs/2612.39492v1>
- **PDF：** <https://arxiv.org/pdf/2612.39492v1>
- **项目：** <https://fastwhirl.github.io/>
- **代码：** <https://github.com/JiajuYin/FastWhirl>
- **核对范围：** 2026-12-25，arXiv v1 2026-12-23 9页全文 §I–V、式 1–9、图 1–9、表 I–VI、参考文献。无独立附录。论文与发布代码/资产口径另列。
- **通读：** 已完成

## 原文摘记

- §III A：21关节 Revo3，20Hz观测窗口；先保持参考姿势0.4s，再 a=tanh(logit)，关节目标由 qref+0.5a 按限位裁剪，和上一目标各半混合。任务连续换目标不重置抓握；20s/50 goals/掉落结束，掉落阈值物体中心距手基座>0.30m。奖励含角度误差倒数、持握完成、动作和平滑成本。
- §III B：每预测步按手指和移动物体相对坐标重新算30 landmark的 p(3), w(3), signed margin(1), outward normal(3)，共300D。w扣除物体平移与旋转局部速度；凸包最大平面 margin非真实最近距离，球用径向。57物理量状态与21 targets、42 tracking features及参数/全局形状送MLP，预测54增量（旋转6D输入→3D增量）；多步误差归一化与robust loss，加几何监督。接触时逐步梯度裁剪基于3×P90及floor，完成判据前向hard、反向STE；非物理模拟器直接可微。
- §III C：多物体两个 independently initialized WM 同一 replay 不同 batch；同一起点、噪声与候选目标，后续 actor 各支随预测状态反应。各支 λ-return 后 J=0.5(G1+G2)−β sqrt((G1−G2)^2+1e−6)，β=.5约smooth min，不逐时取最坏奖励。WM/critic冻结参数反传到actor，twin critic较小值用于 actor，critic在共享起点平均 target、后续各支均衡抽样。
- §III D：DICE 以指令、控制增益、编码器角度与电机相电流联合拟合动力学，区分摩擦和虚高驱动力，模型包括电流一阶滞后、负载相关摩擦、耦合拇指电机、转矩约束及命令延迟。非只拟合角度。
- §IV：Isaac Lab Newton MJWarp 120Hz、decimation6，sphere1536 env、multi1500；每iteration 2 control steps/env。球65mm，判据角误差<0.15rad持续0.15s；多物体<0.10rad持续0.5s，角速度均<0.5rad/s。单卡5090训练事件 P=G/(G+D+Z) 首达90%为28.7min（1353/1501 events），含warmup但不含初始化/评估，单 WM；该时刻没有独立 checkpoint eval，23.4min checkpoint SR≥1=58.43%（925/1583）。多物体平均3.09h/4622iter 首达P90%，全量16000iters平均10.22h、48M steps。表 II 10训练物体 P97.22/SR≥3 78.81/G/D35.61；15未见 P95.71/SR≥3 70.90/G/D24.15。P与20s episode trial success不可混。不同基线60–407M步、不同训练预算；不能以训练P对比独立eval SR。
- 表 III 不用local geometry SR≥3 62.9%，无gradient conditioning49.1%，单WM64.1%，完整70.9%；对应drop rate5.44/8.99/5.25/3.96%。表 IV Turtle SR≥3 9.2、Milk carton12.6，不能称所有物体都泛化。DICE (2ms replay) broadband角RMSE 1.105→1.034°、相电流186.3→110.1mA，拇指耦合1.533→.968°；index MCP电流改善但角RMSE变差、快速步进max误差上升。
- §IV E：真机单策略、9未见物体每20trials=180，至少连续3目标/20s不掉落，任意掉落即失败；真机角阈0.15rad、0.5s与仿真0.10rad有差。170/180 94.4%、walnut/turtle各17/20。无触觉，薄平对象难；无15未见全量真机验证。

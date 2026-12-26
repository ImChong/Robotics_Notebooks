# Certified Exciting Trajectories to Identify the Limbs of a Full-Size Humanoid for Sim-to-Real Imitation

- **类型：** paper
- **作者：** Constant Roux、Mathias Gatineau、Vincent Bonnet、Thomas Flayols、Olivier Stasse、Philippe Souères；LAAS-CNRS、Université de Toulouse、IPAL、ANITI 等
- **论文：** <https://arxiv.org/abs/2612.33252>
- **版本：** [arXiv v1 全文](https://arxiv.org/html/2612.33252v1)
- **项目页：** <https://gepetto.github.io/robot-motion/certified-sysid/>
- **核验日期：** 2026-12-26
- **通读：** 已完成
- **核对范围：** 原文 §§1–5、附录A–E、16编号表及公式图题；作者项目页及真实 links JS 核对 code/model URL，均为空、coming soon；未逐个视觉检查原图、未逐读被引论文，无已发布本项目代码/机器人模型可运行。
- **对应详情：** [Certified SysId](../../wiki/entities/paper-certified-sysid-humanoid.md)

## 精读

1. 逆动力学辨识由刚体质量、一阶矩、惯量及电机/减速器摩擦、转子惯量、偏差等组成线性回归，QR 变换得到可辨识基参数。将每个参数按几何/质量/力矩物理尺度无量纲化，Fisher 信息矩阵由回归矩阵与参考白噪声1Nm@100Hz确定。对角线 inverse Fisher 对应归一化标准差，VIF 对应其他参数共线性放大，不能把精度高和解耦当同一概念。目标臂4%腿5%且VIF≤10；对腿弱可辨识的惯量积采用对角先验，6/16仅由先验确定。先验或模型误差可有偏。
2. 附A Proposition1：偏差来自未建模力矩向残差化列的投影，上界为残差L2/参考σ×参数后验标准差，若先验中心误差需加入先验精度加权范数；不是实际参数误差保证。Proposition2：加长同一混合轨迹，后验方差不增，**对角**先验下VIF不降，故可行时间区间可能为空；没有先验时VIF与重复时间无关。
3. 轨迹设计用短atom信息/秒、master优化时间权重与CMA-ES pricing、最大方差+VIF hinge；从单元每秒信息加入候选后取整数排程与安全转移，对完整轨迹重新计算证书。p均值与softplus平滑、活动罚项可能非凸；作者检查归一化符号，非全局最优证书。附B给2–8s atom、60ms平滑、信息100Hz，约8/12min 28核搜索（非执行时间）。
4. 仿真均值臂74±2s（D-optimal168±16s、IDTD313±90s），腿24±3s含先验（IDTD57±17s，3/5），实际排程平均腿28s且真机34s，臂真机110s；同一无先验设计时间247s，不能把含先验的24s解释为纯数据辨识全部惯性。固定躯干 H1-2：臂4关节，腿/躯干9关节；真实记录500Hz，校准已知载荷的effort gain，柔顺、load friction、速度亏损与延迟为估计模型中的条款，不全部进入部署物理。实际腿误差>90%可重复，白噪声参考低估相关误差，完整协方差需约2min腿、10min臂；首次3/3均证书，第二seed超界（臂误差阈值比1.02、腿VIF11）。固定底座与低速度域，手腕踝未激励。
5. 独立第二seed torque RMS CAD→SysId：臂2.51→0.57Nm、腿2.59→1.29Nm；力盘静态CoP去均值7.6→1.8mm；平衡垂向48.4→9.3N、侧向8.4→10.9N反而上升。总体质量71.4 vs CAD67.0/称重71.5kg（拟合使用力盘，不独立验证）。
6. Sim2Real：9个AMASS重定向动作127秒，mjlab/SuperMimic/BlinkMimic风格，1024 env、5000iter、约70仿真小时/4090约11min；50Hz策略/世界模型、历史10本体步+未来10参考帧，世界模型拟合8步、rollout32步，扭矩惩罚0.3，effort90%。CAD/SysId×DR±四条件15 seeds各共60真机运行，全部无跌倒。无DR基座位置RMS59→33cm，线速度10.5→7.9cm/s，机械功7.8→6.9kJ（约12%）；有DR 50→33cm（不显著）、8.8→7.6cm/s、7.1→6.7kJ（约6%），关节位置跟踪略差。14项指标辨识sim相对CAD更近≥40/60；同策略重放机械功误差中位改善69%，不同轨迹辨识模型的重放误差接近，即辨识模型更好不能独归证书设计。真实执行关节速度超过辨识范围少于4%时间；未验证更快、外载跨本体。

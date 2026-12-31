# MixWorld: Sim-and-Real Co-Training for Robotic World Models

- **原文：** [arXiv:2612.47093v1](https://arxiv.org/abs/2612.47093v1) · [HTML](https://arxiv.org/html/2612.47093v1)
- **作者：** Lei Huang、Abhay Deshpande、Samuel M. Batema、Edison Zhu、Muhammad Zubair Irshad、Sergey Zakharov、Zhengbo Zou、Dhruv Shah。
- **机构：** Princeton University、Columbia University、Toyota Research Institute。
- **提交：** 2026-12-29。
- **核对范围：** v1 HTML §1–6、图1–6、表1–3、致谢、参考文献列表；HTML 无独立附录。核对实验设置与结果分母；项目页补充数据图和视频演示。
- **通读：** 已完成
- **项目：** https://mixworldmodel.github.io/

## 核对摘记

- §3/4.1：95k DROID 轨迹（76k 成功/19k 未成功，350小时，564场景、52建筑）先用于预训练；MolmoBot-Data Franka Pick-and-Place 550k、2638小时、60k+环境与7k资产，以扰动、恢复、重试扩展覆盖。三个同步视角，控制条件为末端笛卡尔位姿及夹爪。
- §4.2/4.3：Ctrl-World 预训练 SVD（1.3B U-Net、2.1M 动作编码器），冻结 VAE 逐视角编码后沿高度拼接；时空 U-Net 使用历史、图像锚和帧级动作/本体 MLP 条件，可选冻结 CLIP。Naïve Mix 更新 U-Net 与 action encoder，模拟采样概率0.9、LR 1e-5，无 DCL；LoRA rank64 仅 attention Q/K/V/output 与 action encoder 共28.7M可训练参数，α_sim=0.5、LR 1e-4/1e-5，λ_dyn=0.1、J=4。只对真实动作以0.5概率 dropout，仿真不丢。DCL 对多时间间隔预测/GT latent 差分作平方误差。
- §5.1：100k steps、batch128、320×192、8 H200、2–3天；默认 Naïve 65k、LoRA 70k；选择依据三评估集×两视角×五指标的改善数。固定70k比较额外单域训练 vs 混训另列。
- §5.2：30+100+60=190真实轨迹、1920 clips；60为作者收集，每20条随机相机、失抓、物间接触。5名标注者510次 A/B。WorldArena EWMScore Ctrl 60.76、Naïve 63.41、LoRA 63.13；作者集外部视角 FVD 600.9→338.2，而腕视角 220.8→223.9 并未同步提升；ELO 872.5→1073.1/1054.4。§5.5 同70k 真实-only 61.63，Naïve 63.56，LoRA 63.13（与默认65k分开）。
- §5.3：3策略×3任务×20次（2相机视点×10初态）真机试验，每模型从真实首帧和本体状态匹配闭环，人工判定9个策略-任务对的成功率。15Hz，chunk15，682步或安全停止。Spearman 0.196→0.475，Pearson约0.24→0.50，MMRV约0.43→0.35。
- §5.4：π0.5-DROID 每轮 N=4 个15步动作块，在世界模型滚动后由 Robometer 选最高，执行前12步，再观察。4个真机 pick-and-place 任务，每任务30次，基线40/120、Ctrl-World搜索43/120、MixWorld搜索63/120。比Ctrl +16.7pp，基线+19.2pp；无实时延迟比较，候选评估不是真实动作已完成。
- §6：模拟主要刚体抓放、混合比例有限；复杂变形和接触任务泛化仍开放，无法从有限9个相关点推断全平台评估可靠性。代码和权重未在官方项目页确认开放。

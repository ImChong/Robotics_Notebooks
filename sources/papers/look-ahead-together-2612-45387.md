# Look Ahead Together, Act Locally: Learning a Shared Predictive Brain for Multi-Robot Manipulation

- **原文：** [arXiv:2612.45387v1](https://arxiv.org/abs/2612.45387v1) · [HTML](https://arxiv.org/html/2612.45387v1)，2026-12-28 提交。
- **作者：** Yu-Yang Sheng、Chang-Hsun Wu、Kuei-Chun Wang、Hung-Kai Chung、Sheng-Yu Huang、Chi-Pin Huang、Yu-Chiang Frank Wang（最后两位共同指导）。
- **机构：** 台湾大学、NVIDIA。
- **发表：** 作者项目与README标注 ICLR 2027 接收，[OpenReview](https://openreview.net/forum?id=zt2ptiGCWN)。
- **项目页：** https://look-ahead-together.github.io/
- **代码：** https://github.com/y-y-sheng/Look-Ahead-Together-Act-Locally
- **核对范围：** v1 HTML 完整 §1–5、公式1–7、表1–6、图1–7图注、AI use statement、附录 A.1–A.3/B/C/D 与参考文献；项目、模型、数据卡及固定版本训练与推理接口。
- **通读：** 已完成
- **映射：** [Look Ahead Together](../../wiki/entities/paper-look-ahead-together.md)

## 核读

1. N 个机器人观测 O_t（各 RGB）与共享文本指令进 Brain；每个 robot 4 个 learnable queries，双向互注意，原 VLM 其他 token 保留 causal。取层8/13/18/23，每个臂 16×896 token，投影到冻结VGGT联合未来多视角后的每 view 261×2048；以有效 view/token 平均的平方误差训练 Brain+projector，H=8在20Hz为0.4s，到片段末用最后帧。没有 action-conditioned counterfactual rollout；未来教师只训练期。
2. 冻结 Brain、缓存指导，预训单臂Diffusion Policy 200 epochs，独立每臂 adapter 50、全网 150；所有1e-4 lr、batch256。ResNet18每帧128、两帧+9×2关节位姿+128语言=402条件；每臂8维关节目标，预测16步执行8步，100去噪步。12处宽128四头adapter零输出初始化保留backbone起始行为。385M Brain可训练、80.1M+3.65M/Expert。
3. 表1 RoboFactory 六任务2–4机器人，150示范/任务，3独立训练×每任务300回合，平均86.8±3.0%，vs从零DecDP33.7/GauDP19.7/CLS-DP37.7；公平预训练控制表3 DecDP62.0、CentralizedDP42.9。表2 clean RoboTwin 4任务×100同种子：73.5 vs55/53；全部仿真。
4. 表3 H=0降至68.0%，不对齐冻结VLM72.8%、仅action联合训练9.8%、单视图80.8%、不多深度81.2%、DA3 76.5%、DINOv2 83.8%。比较行试验规模不同；不可将全部收益归因3D几何。任务序列依赖的叠块增益较大。
5. §4.5 单套预训练团队固定 Brain 和未替换 experts，新增GR00T N1.7动作头+adapter训练；同seed评估拍照100项72→78%，两臂叠块/放食物各300为75.7→84.7、83.3→89.0。不是免训练热插拔，也不证明异质本体随意更换。
6. 附录A.3 四臂Take Photo 1 H200，50测量/5 warm-up，Brain72.37ms、动作526.52ms、总599.15ms，CLS-DP487.84/GauDP848.26（随机权重、CLS-DP近似复现、对照预测8步而非16步）；4幅320×240 RGB8上行900KiB，4×(4×4×896 FP32)下行224KiB/次，不含网络序列化额外耗时。8步×50ms=400ms，计算中位已超预算199.15ms；本地可复用上次guidance是作者推论，并非实际丢包或硬实时验证。
7. A.2 报告 optimizer/EMA B→C持续，但公开 docs/details.md 和 train_expert.py 在 unfreeze 变化时检查 same_stage，仅同阶段 resume 恢复optimizer；三机器人叠块发布权重另有末50轮batch1024和独立20示范选择，与默认训练脚本有差异。C/D 说明遮挡和几何教师误差、真实环境需避碰/监控/人监督。

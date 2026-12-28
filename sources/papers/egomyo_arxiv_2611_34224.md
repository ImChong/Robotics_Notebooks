# EgoMyo: Physical Hand State Estimation from Egocentric Video and Wrist Electromyography — 论文原文核对

- **类型：** arXiv 预印本
- **标题：** EgoMyo: Physical Hand State Estimation from Egocentric Video and Wrist Electromyography
- **作者：** Guanglong Sun, Kanglei Zhou, Ziteng Wang, Nana Wang, Hengkai Tan, Xiaolong Liu, Hang Su, Yi Zhong, Jun Zhu
- **机构：** Tsinghua University（清华大学）· GensPI Technology · AstrAlive Intelligence · Cortix AI
- **提交日期：** 2026-11-25（arXiv:2611.34224v1）
- **摘要页：** <https://arxiv.org/abs/2611.34224>
- **PDF：** <https://arxiv.org/pdf/2611.34224>
- **HTML：** <https://arxiv.org/html/2611.34224>
- **项目页：** <https://egomyo.github.io/>
- **代码仓库：** <https://github.com/SunGL001/EgoMyo>（已开源）
- **数据集：** <https://huggingface.co/datasets/long2333/EgoMyo>（已开源）
- **核对范围：** 通读 `arXiv:2611.34224v1` HTML 全文（§1–§7 正文、表 1–6、附录 A.1–A.4 采集硬件/标注管线/划分/指标、B.1 训练协议与 E 补充讨论），并核验官方项目页与 GitHub 仓库源码入口。
- **通读：** 已完成

## 核心机制与关键数字

1. **物理手部状态联合定义：** $S_t = \{M_t, c_t, f_t\}$——MANO 网格（含 21 关节与 778 顶点）+ 逐顶点接触二值标签 $c_t(v)$ + 法向力 $f_t(v)\ge 0$，聚合为 7 个解剖区域 `{T, I, M, R, P, U, L}`（五指 + 上/下掌）。输入为第一视角视频窗口与腕部 18 通道因果 sEMG 窗口。
2. **EgoMyo 基准（50 被试、100 只手、33,989 条 trial、5.75M 帧、53.3 小时）：**
   - 采集：51 名右利手成人采集（剔除 1 名未标定峰值力超过 1.5 IQR 离群被试，余 50 名）；1 台固定侧前眼高第一视角相机 + 4 台环绕 RGB 相机（Astralive Cube 1.0，30 Hz，硬件同步 ≤10 ms）+ 18 通道 Cortix AI 腕部 sEMG 手环（2 kHz）+ Sensel Morph 平面压力板（105×185，30 Hz，**裸手按压**）。34 种接触构型（31 种手指组合 + 3 种掌面），每手两次独立重新佩戴（session）。
   - 标注：HBR Engine 多视角 2D 关键点三角化 → SeqHand 时序精炼 → WiLoR 初始化 MANO 拟合 → 固定外参把 Sensel 压力映射至手面三角形并按重心坐标抬升到顶点。**注意：** 压力值由厂商 SDK 换算为牛顿，**未做独立参考载荷标定**。
   - 划分（无跨 trial/窗口泄漏）：Cross-trial（20,399 / 13,590）、Cross-session（第一佩戴 16,995 / 第二佩戴 16,994）、Cross-subject（35 人 23,797 / 15 人 10,192）。
3. **三条受控分析发现（§4）：**
   - **Finding 1（粒度互补）：** 单模态下 sEMG 定位差（MPJPE 12.40 vs 视觉 7.39 mm、接触 F1 0.706 vs 0.843），但接触区域力幅估计更准（5.33 vs 6.35 N，除下掌外全区域领先）；给定真值接触时总力误差 5.62 vs 7.31 N。
   - **Finding 2（区域性互补）：** 加 sEMG 后各区域接触 F1 提升 1.2–7.6 点、力幅 MAE 下降 1.01–7.34 N，增益与视觉误差强相关（接触 $\rho=1.00, p=0.0004$；力 $\rho=0.93, p=0.007$），中指/无名指受益最大。
   - **Finding 3（接触支撑耦合）：** 将融合模型预测的力幅放到真值接触而非预测接触上，总力误差从 5.25 降至 4.48 N；无支撑约束时 88.7% 的帧在非接触区泄露 >0.1 N，限制到预测接触支撑后降至 12.7%（降 76.0 点）。
4. **MyoBridge 架构（§5）：**
   - **GME（Granularity-Matched Encoding）：** 冻结 WiLoR ViT-H/16 视觉 token + 因果 TCN/残差卷积 18 通道 sEMG 编码器（先仅在训练集用对称 InfoNCE 与视觉特征对齐预训练 20 epoch，温度 0.07）+ Mixture-of-Transformers（MoT，共享注意力 + 模态专属 FFN）。
   - **RGF（Region-Gated Fusion）：** 汇聚为 7 个区域状态 + 1 个全局状态，每区域用独立 sigmoid 门控注入 sEMG 残差并做 $0.9\tilde{h}+0.1\mathrm{LN}(\tilde{h})$ 混合。
   - **RSD（Region-to-Surface Decoding）与 CSFF：** 网格头回归 MANO 位姿与形状 → 顶点查询抬升 → 接触支撑力场将区域力幅 $\hat{F}_{t,r}=\hat{C}_{t,r}\mathrm{softplus}(D_m(h_{t,r}))$ 按接触掩码内 softmax 分布到顶点（推理时低于 0.5 阈值的顶点力**严格为零**）。四项任务损失以同方差不确定性加权（顶点 $\ell_1$、区域力 $\ell_1$、接触 Dice、区域内分布交叉熵）。
5. **主要实验结果（表 2，3 个 seed 均值±SD）：**
   - **Cross-trial：** MPJPE **3.26±0.03 mm**（WiLoR 6.16、MoT 6.51、HBridge 5.42，相对 HBridge 降 **39.8%**）、PVE **3.30 mm**、区域接触 F1 **0.95**、区域力 MAE **0.86±0.01 N**（降 **18.5%**）、表面接触 F1 **0.88**、顶点力 MAE **0.29 N**（略逊 HBridge 的 0.28 N）。
   - **Cross-session：** MPJPE **5.35±0.02 mm**（MoT 10.69，降 **49.9%**）、区域接触 F1 **0.87**、区域力 MAE **1.59 N**（HBridge 2.29）。
   - **Cross-subject：** MPJPE **7.84±0.10 mm**（MoT 14.41，降 **45.6%**）、区域接触 F1 **0.83**、区域力 MAE **2.44 N**（HBridge 3.08）。
   - **消融（表 5）：** w/o sEMG（MPJPE 3.26→5.73 mm、力 MAE 0.86→1.93 N）；w/o Video（MPJPE→12.70 mm）；w/o GME（3.83 mm / 1.06 N）；w/o RGF（4.31 mm / 1.02 N）；w/o RSD（3.44 mm / 1.09 N）。
   - **时序稳定性（表 6，120 trial）：** 接触段 F1 0.857（WiLoR 0.659）、力起始误差 105 ms（WiLoR 827、EMGFormer 219、HBridge 125）。
   - **计算量（表 3）：** 总参数 648.69 M（含冻结 WiLoR），可训练 **9.41 M**，解码头 0.712 GFLOPs / 0.0284 ms/帧（批量、不含视觉编码）。
6. **作者自述局限：**
   - 仅覆盖**桌面平面裸手按压**（配被动腕托支撑），不包含自由抓握、曲面物体与切向剪切力。
   - 跨佩戴与跨被试的 sEMG 漂移仍是开放难题；压力值依赖厂商 SDK 转换，未经独立测力台标定。

## 对 wiki 的映射

- [paper-egomyo](../../wiki/entities/paper-egomyo.md) — 本论文唯一详情节点
- [EgoMyo 官方项目页核查](../sites/egomyo-github-io.md)
- [SunGL001/EgoMyo 源码核查](../repos/egomyo-sungl001.md)

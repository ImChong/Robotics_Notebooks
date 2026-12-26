# NeuroCRISPR: A Weight-Space Programming System via Generalized Schur-Complement Absorption

- **类型：** paper / technical report
- **作者：** Ziyang Huang、Xuan Yang、Yubin Guo、Kaiming Xu、Jiachen Zeng、Yifei Tong、Dinglong Fang、Wei Yin、Xun Cao、Xiao-Xiao Long（南京大学、LogicOrigin）
- **论文：** [arXiv:2612.29914v2](https://arxiv.org/abs/2612.29914v2) · [PDF](https://arxiv.org/pdf/2612.29914v2)，2026-12-18 v1 名为 ASPIRE，2026-12-22 v2 改名 NeuroCRISPR；同一 arXiv ID，不重复建页。
- **项目：** https://neurocrispr.github.io/
- **核对范围：** 2026-12-26 获取 v2 PDF（实际 pdfinfo 82 页、末页 G 页码82；arXiv 评论写83页），逐页阅读摘要、§1–5、公式/算法1–4、表1–32、图注、参考文献和附录 A–G、F.1–F.21（表F1–F44）；图像定量信息据正文/图注，未逐像素检验原图。读取项目页 HTML 及 stories.js（17 个展示分组，不能与论文21项实验数量直接等同；未下载视频），核对原文 F.2 指定的 ProgVLA-GSchur-MetaWorld 固定 revision cddd0cf39d483d0fedaf35d3bbbd2266530a48d6 文件元数据/模型卡、压缩与策略代码、结果 JSON、导出 manifest；未反序列化权重或全量复现。PDF SHA256 8d2d40204cd035702fbe899e87fd49e67e5bf25bcbb36d0ff2be81f6b6a2b870。
- **通读：** 已完成
- **发布边界：** [ProgVLA 子实验资产](https://huggingface.co/wdashidsdfd/ProgVLA-GSchur-MetaWorld/tree/cddd0cf39d483d0fedaf35d3bbbd2266530a48d6)（非 gated，模型卡 Apache-2.0；含 PyTorch 源码、三种子基础权重、部分压缩权重与日志）。未在完整报告/项目页找到 21 个实验统一实现或完整 NeuroCRISPR 编辑检查点；不可把子实验当全部开源。

## 理论与验证

- §3.2 / A：A∈R^(N×d) 为校准特征，W∈R^(q×d)。释放列 R、保留列 S，通过最小二乘拟合 A_S U^T ≈ A_R W_R^T。令 G=A^T A/N，U*=W_R G_RS G_SS^(-1)，W'_S=W_S+U*, W'_R=0；误差为 trace[W_R(G_RR−G_RS G_SS^(-1)G_SR)W_R^T]。精确吸收只在被移除输出落入保留特征列空间时成立，奇异使用伪逆。ridge 惩罚与未惩罚 residual 不等价。
- §3.2.2 / B：中心化（若 bias 可变）、输入权重、正则矩阵 H、P=H^-1 和输出敏感度 M；组成本 trace[(W_R^T M W_R)(P_RR)^-1]。单列成本 w^T M w/P_pp；顺序 OBS 更新 W/P，在固定二次目标和精确算术下累计等于当前前缀组成本，而非全局最优选择。逐层重新采集修改后特征并拟合原输出，动态预算分配依赖可分成本假设；部署精度后重新测 RMSE、尾部风险、保护方向与端到端指标。多层近似不保证全局最优，物理误差预测的平方和假设忽略交叉项。
- §3.3 / C：可以释放的数量（compressibility）≠目标/保护样本可线性区分（identifiability）≠可独立表达的目标方向（writability）。Half-Space Gating 用输入权重/偏置触发、输出列提供矢量修正；ReLU 负侧精确静默，GELU/SiLU 仅在特定有界条件下尾部衰减。固定特征及门响应时，k_eff=rank([Φ_C;Φ_T])−rank(Φ_C)≤r；保护子空间可用 null-space 拟合。校准/测试二阶矩支配假设 G_test≼κG_cal 才有局部误差转移界；OOD 新方向无法靠数值正则自动覆盖。
- §3.3.3 / D：Schur-Bus 通过已有网络中的 sender/relay/receiver 传递条件；共享消费端、归一化及 attention KV 均需检查，测量实际信号是否可分，不能假设任意网络都能路由。§3.4 / E：共享补偿 + 各规则私有切片；关输出列仅关闭直接贡献，回到共享状态不同于恢复原始 W0，精确恢复需要保存原所有被改字节与 buffer、重新生成依赖缓存；非线性重叠规则需联合测试。E.2 长任务流的固定特征线性读出另加计算/存储，不等于原生零参数编辑。
- 本地仅以 NumPy 随机小矩阵核对式(2)–(4) 残差与 Schur cost 一致、线性依赖下精确补偿和 rank-nullity 示例；不是作者代码或机器人实验。

## 21项实验核对（原文 §4 与 F 对应，均作者报告）

| 项目 | 主要结果与限定 |
|---|---|
| F.1 π0.5 | G-Schur 单宽度移除65.6% FFN，33/40 对照直接/混合27/40、14/40；50%移除38/40。部署12层学生额外减深、减头、蒸馏1500步、10→4去噪：非 embedding 2.8268B→0.9229B，LIBERO 383/400→380/400，RTX PRO 5000编译含前后处理46.67→14.21ms；不可归因于纯闭式算法。 |
| F.2 ProgVLA v2 | 4层4096→1024 GELU；3000示范帧×4 flow times，8集成步预测4动作执行2；三种子600配对，原590/600、同索引直接剪250/600、补偿588/600（339改善、1退化）。1.341M参数；独立0.101s求解/2.354ms timing 用另一配置。 |
| F.3 SuperMimic | 仿真96 clips/328 trials；原320/328、幅值247/328、补偿307/328；参数少30.2%，8,192固定索引动作误差30.18→12.09%，Xeon 单线程 ONNX 2.216→1.875ms。参考730维→32潜变量 + 1017历史→29输出；不是 MimicNow。 |
| F.4 LingBot-Map V1 | 76块保持深度，1.158B→810.5M，固定30%预算后随机探针，116.62s/9.21GiB；VBR七路ATE原31.15/同mask35.67/补偿30.86m，7-Scenes CD4.74/5.68/4.41cm；此前比例探索参考真实片段，非完全不使用任何真实数据。 |
| F.5 PINN | 19宽度×3种子，总57/57同mask优于直接剪；四分之一宽度两物理场相对原模型的漂移0.5126→0.0292、1.0028→0.0178，预测 R²0.99998；不是物理 ground truth 误差。 |
| F.6 Transolver2D 等 | 八checkpoint×9宽度共72，实测相对物理误差预测R²0.9818；近似正交交叉项，不能预测5个负增量；多层芯片冷却联合拟合R²0.1315，6预算仅2胜uniform。 |
| F.7 G1 | 独立 mjlab 98维本体/命令/相位输入、512/256/128 ELU→29动作50Hz，仿真PD500Hz。6条2050观测校准、无独立验证划分，三组手势 72/72平地、171/192扰动；17/21失败来自地形，速度误差上升。单独后空翻0.42s为编辑时间，32/32仿真落脚、31/32恢复前进，非实机技能验收。 |
| F.8 SAM3 | 4–16 native slots，8概念，工业箱6/6 IoU0.996，22场景4折均0.770（适配器0.788），不同实验不可混用；部分近似类别误报。 |
| F.9 LeWM-Cube | 原18.03M→14.42M压缩→14.44M含额外49个 head units；48门 Adam 2200步、1 latch闭式；原3/24、压缩2/24、写入15/24联合避障，到达23/24。OOD腕重置联合仅4/24、到达11/24（压缩20/24）。CEM未改但不是无新增参数或全程闭式。 |
| F.10 NeRF/NeuS/NeRO | 局部迭代700/800/900/850步等，保持参数；NeRO 36视角不排除边界45.07 vs41.18dB，排除0.015带变成76.66dB；椅子128/128依赖姿态+尺度对齐网络，固定坐标1/128。 |
| F.11 LingBot-Depth | 12块1024 slots，局部640/720步与临时低秩融合；镜玻璃相对自拟平面0.345→0.155，固定原始平面0.345→0.209；NYU Kinect AbsRel约0.065，7/40恶化，不是真值玻璃深度55.1%提升。 |
| F.12 VGGT-Ω | 109.8KiB权重patch，类别移除IoU提升31.7–48.5pp，146无目标场景旁路误删0–0.11%；同图背景误删更高（人11.474%），16接收slots另局部优化480步。 |
| F.13 F5-TTS | 目标一人16/16静音、10控制40/40非静音；240+600局部更新，开发阶段检查过部分测试请求，并非全独立或任意说话者保障。 |
| F.14 SDXL | 5类显式 erasure 40% UCE→84%，非目标50/50保留；压缩8.1%后92%、控制94%，分类器漏检不是安全证明。 |
| F.15 SAM3 | 14 slots，210视频帧685 detections→0；静态交互框/点人像覆盖仍2.2/2.9%，同框其他对象保留有退化，不是全面隐私保证。 |
| F.16 VGGT fisheye | 20%被释放后对synthetic fisheye局部600步；4场景180度RMSE1.34→0.38m，真实KITTI单帧射线26.6→9.1度，8-view pose-coupled 32.78→45.25度恶化、黑边捷径；不等于真实全场景3D真值验证。 |
| F.17 InfiniSplat v3 | 27独立场景约99.8% studio floaters去除，17真实0触发；600局部步骤，46含19开发场景；纯白前景生存77.04→13.14%。 |
| F.18 Qwen2.5 | 1.16%权重、650局部步骤；重复23/24 exact stop，首次11/24；首次与延迟未授权规则不如原长prompt，缓存单轮几乎不加速，不能替代权限系统。 |
| F.19 DeepSeek-R1 | GSM8K 49→53/60、MATH15→23/40，生成−23.9/−11.3%；512硬cap MATH 27/40更好，严格单闭合标签49/60和20/40，统计显著性依赖口径；计数器软开关。 |
| F.20 Seed-VC | 6 slots、闭式；144平衡/60真实转换目标ASR检出129/144、53/60→0，不是保证语义完全消失，真实短语样本分布28/1/1。 |
| F.21 π0.5 相机故障 | 12层，2000帧校准，64 wrist tokens重建+25矩阵修复，临时黑屏32/200→179/200；全程黑屏0→139/200（估计单独89、expert单独115）；0.05ms只计pointer切换非整个故障恢复，storage168.23MB，110522帧标签与注入相符而非真实检测泛化；100次25/25地址及字节恢复。 |

## ProgVLA 公开资产的边界

[固定 Hub revision](https://huggingface.co/wdashidsdfd/ProgVLA-GSchur-MetaWorld/tree/cddd0cf39d483d0fedaf35d3bbbd2266530a48d6) 的三基础权重 LFS SHA256 前缀 93b78ea94441 / 57d933b27b1c / f6b521a05758 与 F.2 一致，体积各约36.33MB。另有 seed42 compact 803136参数、tiny484416参数、安全门6.12M及数据/日志。导出 manifest 不包括论文 1.341M 三种子同 mask 精确复现产物；公开 r3 JSON 的 P2_FFN25 为96/95.5/98.5%，不等于 v2 F.2 的98.5/97/98.5%（197/194/197 /200）。不能把旧实验 README 7.63×/12.64× 当作最新版配对结果。gschur_vla.py 中 compute_obs_order、solve_gschur_refit、compress_progvla_gschur 对应序贯排序、补偿和物理压缩，另有可选 low-rank SVD 与 readout heal。代码3文件 AST 核对通过，未运行。仅此子实验源码权重公开。

## 对 wiki 的映射
- [NeuroCRISPR](../../wiki/entities/paper-neurocrispr.md)

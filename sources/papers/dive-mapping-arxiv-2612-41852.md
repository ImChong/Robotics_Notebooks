# DIVE-Mapping: Metric-Divergence-Guided Large-Scale Multi-Session LiDAR Mapping

- **论文：** https://arxiv.org/abs/2612.41852v1
- **全文：** https://arxiv.org/pdf/2612.41852v1 （2026-12-25，18 页）。
- **作者：** Xiaoyi Zhong、Lijie Wang（共同一作）、Xieyuanli Chen、Yuxin Fan、Shuhang Ji、Kenghou Hoi、Qianhao Wang、Jialiang Hou、Fei Gao（通讯作者）。
- **机构：** 浙江大学控制科学与工程相关 Institute of CyberSystems and Control、湖州研究院、Differential Robot Technology Company, Ltd.、国防科技大学智能科学与技术学院。
- **核读日期：** 2027-01-01。arXiv 预印本，作者 Lijie Wang 主页标为 T-RO 2027 Underreview；未确认录用。
- **核读范围：** 18 页 §I–VII、公式 1–29、表 I–IX、图 1–13 文字；逐图核对图9/13 的图例及数值，参考文献目录，不声称逐篇通读引文。参考文献后无附录；未获得独立多媒体附件。
- **通读：** 已完成

## 原文要点与实验口径

- §III：前处理为每 session LIO 得去畸变 keyframes、局部 poses 与连续里程计边，BTC 检索、ICP 验证、GTSAM 初始 PGO 提供粗全局对齐。研究后端从该输入开始，不是从原始传感器启动的在线 SLAM。
- §IV Eq.1–8：0.05m voxel 下采样，最近邻距离 gate 1.50m；截断半正态与均匀离群分布的混合 EM 拟合距离（截断归一化系数依赖 sigma，不能直接用非截断 RMS 替代）。初始化条件 inlier 0.5、scale 1.4826×中位数；最多50轮或双参数变化 <1e−6；scale 0.02–75m。有效支持 N_eff=责任和，π_global=N_eff/N_all，D=σ/√π_global。Fig.3 显示三 session 最大两两 D 从3564.57到0.2968m。低残差并非充分条件，低重叠也抬高 D；方向性对应非对称，非正式距离公理证明。
- §IV Eq.9–12：固定对应关系、SE(3) 右扰动 rotation-first，目标邻域 K=20 PCA 法向投影后 j=nᵀJ；I=(1/σ²)Σ γ jᵀj = N_all/D²·G。无法估法向的点仅参与 EM；G 按 N_eff 归一。I 半正定/可秩亏，法向符号不影响外积。此 I 是几何证据和方向性权重，不是校准传感器概率协方差或方向可观性的全局保证。
- §V-A：候选搜索半径 min(30m,2.5m+1%·累计里程合成量)，同一 session 使用累计距离差并排除间隔 <20s 的邻近帧。连通分量经 RAP 初配准、逐边 GICP fitness<1.0 验证；连续重叠区域不限于稀疏回环窗口。
- §V-B Eq.14–19：以 1.5m 体素平面、最小协方差特征值求和作为局部空间 BA 目标，每个子问题固定一帧。预 BA 信息用 S=diag(1/10 I3,I3) 缩放旋转/平移量纲；按 trace/6×(effective rank/6)^0.5 打边权，扫描边阈值分裂并选择 Ncut≤0.06 的最小归一化切割，少于20帧的分量舍弃，超过120帧才递归尝试。120 是软触发值，无可接受弱边界可保持超限，Table VI Library 199帧、TUHH 121帧。
- §V-C Eq.20–23：每一对只使用一次测量（BA 内以 T_BA 取代里程计；未覆盖里程计保持），重新计算 Ω_post，D≤0.75m、N_eff≥0.05N_all；归一化坐标保留 λ>1e−3 λ_max 的 eigenspace，构造秩自适应因子。没有可靠几何的非里程计边舍弃，里程计边保留固定 1e−4 I6 covariance，逐分量锚定第一帧后 GTSAM PGO。失败 gate 不意味着轨迹一定正确，保留 fallback 是连通性选择。
- §VI-A/B：五公共数据集 MCD/Oxford Spires/S3E/MARS-LVIG/GEODE 14 序列（GEODE 跨 VLP-16、OS1-64、Avia），另三自采四旋翼记录组（Mid-360，2/3/6 次飞行）；五种 LiDAR 类型的作者归类含 Ouster OS1-64/128。LVIG 原连续 session 分段并约120m人工重叠。统一参数，i7-10700KF、64GB、ROS C++。HBA/LAMM/LEMON/DIVE 同 LIO frontend（S3E LIO-SAM，其他 FAST-LIO2），对照 HBA 经多 session 改造，其他全 SLAM 路线可用不同原生管线。
- Table III：所有 session 联合时间同步并以一个刚体 SE(3) 对齐 GT（无 scale），成功定义 × 为 ATE RMSE>50m。DIVE 14/14 最低；逐序列相对误差简单等权平均，相对 HBA 51.5%（14），Voxel-SLAM 48.9%（12 共同有效），LEMON 53.3%（13 共同有效）。GEODE Offroad 0.3183m、Tunnel 0.7497m。不是相对误差总体加权，也不是导航成功率。
- Table IV：KTH/Blenheim Palace/Island AWD、CD、COM均第一，COM 86.76/88.44/99.51%；AC 第一仅 Blenheim，另外两项 HBA 更低；SCS 亦非全部最优。0.05m map voxel；AC/COM 0.5m，AWD/SCS使用3m voxel≥100 points/map。Table V Dormitory 70.66% overlap coverage、厚度0.106m；自采 reference 是本方法最终 poses，coverage 自身按构造100%（不列），不能当独立真值；Campus-East厚度0.089m，Crescent-Bldg 0.080m。
- Table VI/VII：Library w/o split 571帧导致 ATE1.984m→完整0.9495m（max199），Christ Church w/o split 2.5542m→0.05163m；Town固定分片3.252m，完整1.056m；Scalar isotropic PGO Town 10.91m→1.056m。四序列 Full 优于其 ablation；固定 covariance oracle sweep 25 配置。
- Fig.9：MCD/Oxford 每10m选11帧 query、从目标图排除该11帧，共用 GICP refine；误差<1m 成功，按至少一个方法成功的 union 查询集，而非所有查询。BEVPlace++/RING++/BTC SR=72.5/91.1/64.2%，FP-RMSE=0.701/0.551/0.782m，失败按1m惩罚。三 descriptor 的最优是条件结论。
- Table VIII：相对于两方法候选关键帧集合并集的 RC，NTU 16.12→100%、Dormitory 42.80→91.36%，对应 ATE 降43.3%及44.4%，不是全地图空间 coverage。Table IX 只统计已通过后端 gate 的 BA pairs，5 个数据集（不含 GEODE）D median 0.1192–0.2831m；有选择偏差，不能外推未通过 gate 的严重误配。
- §VI-F：构建3个50×40m场景、2种姿态共6 pairs，6扰动方向/随机种子每档36 trials；平移、旋转、crop、坐标噪声各自改变。控制实验上调 EM 50→200轮、关闭 min support（至少6 gate对应），不是部署参数；低 overlap 主要改变 π_global，噪声抬高 σ，大平移破坏混合假设可突变。
- Fig.13：对已预计算的粗对齐输入，16 CPU threads、每序列10次运行，100ms采总 RSS，包含数据读取，不含LIO/BTC初始处理。Dormitory 78.0 vs470.1s（约6.03×），Staging-Yard 32,223 poses，115.2 vs265.9s，14.78 vs36.68GiB（−59.7%）；五序列 1.3–6.0×、内存降42.3–59.7%。未宣称实时。
- §VII：密集重叠候选配对带来二次复杂度；严重 drift 破坏粗对齐时覆盖受限；长期结构变化下地图维护尚待研究。

## 独立数字/代数核查（非算法复现）

由 Table III 重新计算逐序列相对 ATE 改善均值：51.4943%（HBA）、48.8591%（Voxel-SLAM）、53.2615%（LEMON），与原文四舍五入完全一致；由 Fig.13 得 speedup 1.339–6.027×、RAM 降 42.294–59.706%。NumPy 合成 fixture 核对 Eq.8 低 overlap/高残差的等价影响、Eq.10/12 矩阵相等、水平面法向下 yaw/XY 不可观、Eq.23 保留3个 eigendirections、有效秩1与6、Ncut 保留强耦合。断言通过，不是 RAP/GICP/EM/PoseGraph 完整实现，也未获得数据执行或 GPU/CPU 实测。

- **映射：** [DIVE-Mapping](../../wiki/entities/paper-dive-mapping.md)

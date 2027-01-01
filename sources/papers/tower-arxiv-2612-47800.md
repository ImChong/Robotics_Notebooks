# TOWER: A Physically Grounded Benchmark for Contact-Rich, Long-Horizon Bimanual Manipulation

- **类型：** paper
- **论文：** https://arxiv.org/abs/2612.47800v1 · https://arxiv.org/html/2612.47800v1
- **作者：** Chak-Wing Mak、Zewen Yang、Xiaojie Zhang（共同一作，Zhang 项目负责人）、Guanyu Zhu、Yuhan Rui、Yu-Kai Wang、Yinyu Wu、Chuyao Fu、Kuangzhi Ge、Shengjie Gao、Kevin Zhang、Xiaowei Chi、Yike Guo、Sirui Han、Shanghang Zhang（后两位通讯）
- **机构：** 北京大学、香港科技大学、Muka Robotics
- **核对范围：** v1 全文 §1–5、公式1–17、图1–22图注、表1–23、参考文献和附录 A–I；核对官网正文、数据卡及代码固定版本，未逐帧核对演示或运行 GPU 仿真。
- **通读：** 已完成

## 任务和指标

六种积木塔任务 A交叉转移、B双块转移、C抽取堆叠、D侧向插入、E逐层推倒、F工具辅助抽取。2/3层共12配置，G/P固定计数 A2/2→3/3，B4/4→6/6，C1/1→2/2，D1/1→2/2，E3/3→6/3，F5/3→10/6。抓取→抽取算一个 G；未开始/失败仍计计划分母，重试不重复信用。TSR 整任务需全部操作且终态稳定；LHPR=Σ(g+p)/Σ(planned_g+planned_p)，允许前面失败后面成功；GSR/PSR 各按计划数。非目标块中心位移>10mm每块每操作计一次，跨操作可重复，排除当前目标/固定台座/工具。ODR=ΣD/Σ(C+1−s)，可>1，分母不是实际尝试数。稳定放置/插槽10s，C 堆叠高度±15mm。政策引发停止/超时有效失败，外部硬件/通信故障无效。两标注员加第三仲裁；真实/仿真 TSR 一致98.75%，LHPR90.63/91.88%，扰动计数差≤2一致95.00/94.58%。所有论文指标用人类标签。

## Real2Sim

两台 AGX NERO 7DoF+夹爪，CAN 1Mbps，四 D435if 640×480@30FPS，示范源18D=双臂(7 joint+lift+gripper)，训练10Hz同步采样；模拟16D关节控制，lift固定。CAD+照片纹理，标准块105.6g vs 实测102.04±3.37g。静态相机右前用ICP/轮廓/深度优化，左后验证，留出5/20帧，IoU .9353/.9095；腕部左 .727→.855，后腕名义 .912 优于优化故保留。测96.6g块力计10次静/动，每对材料：Jenga/Jenga .551±.046/.263±.029；Jenga/PLA .392±.073/.242±.027；逆拟合PLA .234/.221是建议值，最终SIM确认Jenga参数。各臂28拟合/28留出自由运动；两阶段CMA-ES（8种群×12代，各阶段），先armature/摩擦/延迟，再PD。等权四运动类型，以记录时间戳插值。拟合延迟5/10ms（非实测RTT）；左位置1.693→1.218deg、速度.507→.278rad/s，后1.705→1.390与.508→.248；后J4/J7反而恶化26.2/19.1%，拟合暂定，参数不唯一。归档实验 Isaac Sim 5.1 PhysX 120Hz物理/30Hz仿真4子步，RGB640×480，420秒，固定布局，16命令再观测。公开6.1版本不同。

## 评测

12,000 训练演示（6000真机遥操+6000仿真脚本），另48验证；总455.7h。pi0.5、StarVLA-alpha、Fast-WAM、OpenWAM 各为每个任务层/域独立训练/评测，REAL和SIM分别训练与评测而非跨域零样本或同权重。10试验×4×12×2=960，48配对均值。原始成功操作数 Pearson r=.880、MAE=.994；官网归一化LHPR r=.668、MAE16.8pp，说明任务长度缩放影响。归一化 MMRV .1217；计算严格有向排序反转对应最大真实归一化差。31个零TSR配置LHPR11.9–77.5%，Fast-WAM真实D3L平均3.1/4但0/10整体成功。2L→3L LHPR79.62%→63.19%，五类下降。ODR OpenWAM/StarVLA交换前两，Fast-WAM/pi0.5第三第四，去掉失败+1排名不变。失效类别204暂定样本并非穷尽（103阶段明确/101任务推断），比例分母全部480每域。

## 复现范围

论文附录 I：公开版本 Isaac Sim 6.1 自动状态评分、短截止时间、600固定场景（每配置50）、600选中模拟HDF5；其结果须与论文 human-scored 5.1/420s 区分。完整训练演示、检查点、人类标注、Real2Sim构建和真机评估工具未发布。代码 Apache-2.0，资产与公开演示 CC BY4.0，详见许可。公开评估器与论文标签聚合分开。

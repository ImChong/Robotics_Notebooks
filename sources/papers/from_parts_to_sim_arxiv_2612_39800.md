# From Parts to Sim: Bottom-Up Autoregressive Generation of Sim-Ready 3D Assets

- **类型：** paper
- **作者：** Xinyu Lian、Jian Mao、Wanshui Gan、Jinghao Yan、Kaixu Chen、Manwen Liao、Weipeng Zhong、Qiao Yu、Yunsong Zhou、Jiafei Cao、Chunhua Shen、Guang Chen、Bo Dai、Zhaoyang Lyu；复旦、上海 AI Lab、同济、中科大、港大、上海交大、浙大、上海创智学院。
- **原文：** <https://arxiv.org/abs/2612.39800>
- **版本：** [v1 HTML](https://arxiv.org/html/2612.39800v1)，2026-12-23 UTC，51页，15图；作者项目及arXiv标注ICLR 2027、论文CC BY 4.0（不等于代码或资产许可）。
- **项目页：** <https://yinoqifu00.github.io/parts-to-sim/>
- **核验日期：** 2026-12-26
- **通读：** 已完成
- **核对范围：** v1 HTML §§1–7及声明、附录A–P（包括评测prompt、token语法、纹理、84个编号公式、8表、15图题和引用目录），官网结果表及Fig5文字替代说明核对；没有公开实现、权重及数据可运行，未逐图视觉检查全部原始PDF；未运行仿真或实机。
- **对应详情：** [From Parts to Sim](../../wiki/entities/paper-from-parts-to-sim.md)

## 主要事实与边界

- 独立细粒度mesh component、多个component组成一个rigid link、link之间用有向根树joint连接。每component只归一个link、每link至少一个，K≤N；canonical rest geometry由FK映射到任意q。先全局layout再组件、CreateLink封口、CreateJoint记录，像程序一样可编辑；part-aware语法全局DFS后结束，不虚构缺失关节标签，sim-ready先kinematic DFS再link-local几何DFS。
- MegaParts因果VQ-VAE将mesh局部归一到[-1,1]³，采样点与法向，球面VQ codebook65,536，Qwen3-VL-8B词表新增独立geometry tokens。prefix长度2^4–2^12，rate-distortion自适应。SDF+marching cubes，默认逐component 1024³；先对齐词表投影和LM head再AR，codebook冻结。布局/几何/link/joint每族独立平均再平均，避免多达256K token几何盖过稀疏物理监督。430K part-aware+30K sim-ready数据（非公开下载量），从100K阶段两个源1:1采样，而不是按数量比例。Megatron BF16 global batch256，37k更新，context20K/50K/100K/150K/256K分别20k/5k/5k/5k/2k steps，TP4，CP1/2/4/6/8，峰LR5e-5。
- 数据Mobility-PhyX从Infinite Mobility及外部数据语义部件和支撑点检索，子树/父树双向替换、接口统一尺度、重建placement/axis/origin/limits并加碰撞限制。辅助连通收缩只决定排序，不改变原始几何/拓扑。来源类别人工适用性筛查。
- link mass训练估计m=ρδVbbox，δ用同类人工/VLM注释统计Gaussian采样；真实空心/不闭合mesh不能直接当体积。推理直接生成质量与材质，CoM/inertia由collision geometry+mass确定性派生。关节由语义行为中间量产生，而不是直接凭图测真实D/K：非恢复K=0，移动D=F*T/Δx，转动D=F*力臂*T/Δθ；恢复移动K=Fhold/Δx，D=2ζ√(Km)，转动K=Fhold*力臂/Δθ，D≈2ζ*惯性力臂*√(Km)，ζ1.0–1.2。child质量代替有效质量、点质量惯量近似；真实摩擦、卡扣、缓闭、非线性未建模。作用力不是actuator effort limit，后者为独立字段。
- VLM注释与专家更正比较，平均更正4.82%，连续量平均相对差7.74%，force range更正20.8%且平均差12.9%，材质1.21%、质量1.09%/5.22%、恢复类型0%、时间1%/5.09%。没有物理测量GT；质量、阻尼、刚度评估相对专家更正先验（D、K还经公式换算），非系统辨识误差。
- PBR：各part UV放格子并一次TRELLIS.2 material inference、重采样/裁回每part；纹理文字图案agent先清除细节、生成基础材质、逐标定视角重新插入、生成剩余项经可见性与角度加权UV bake，OCR/几何边缘校验。不需再训练TRELLIS.2，不意味着端到端完全不使用生成模型。
- PartNet-Mobility held-out，目标资产及其VLM和专家标注排除于训练、检索、增强、校准统计。图像输入 PSNR12.17（30视角**深度**PSNR）/CD.02/F.52、scale.19、material10.01（表面材质图PSNR）、kinematic.88，文本10.71/.80/CLIP-T22.8（8视图normal map，不是PBR RGB）。Joint type.92、轴3.4°（轴符号等价）、origin.21按bbox对角线归一、limit.03（转动2π/移动bbox），load100%（其他多组也100%，非绝对领先）；质量.07、阻尼.09、刚度.05是匹配且有定义项相对专家先验的NMAE。
- GPT-5.6 Sol逐预测与GT单关节视频独立评分，匹配一对一，五准则part/type/axis/range/stability权重.20/.25/.25/.20/.10，各0–4，分母max(Nref,Npred)惩罚漏/多关节；不看非可见D/K。独立层级 Hungarian组件/rigid link，component F1 .80、grouping ARI .75、joint F1 .84、edge F1 .90。取消族平衡 .74/.43/.52/.63；将每个component当固定关节link TypeAcc .22，geometry PSNR11.73；按link合并mesh TypeAcc .94但PSNR3.21；全模型.92/12.17，布局先生成8.08→12.17。
- 作者定义 USD/Isaac Sim为执行主格式，URDF为交换，标准URDF不能全表达刚度和drive字段，配套转换恢复；模型直接生成mesh/link/关节与行为描述，resolver派生SI D/K、COM/inertia，非额外网络。验证根树、无缺失mesh引用、变换/参数有限、各关节全范围动作且固定时长PhysX无发散/阻碍碰撞；并非实例物理精度、安全认证。
- Franka + Robotiq85，原π0.5在真实三任务试验全失败；生成资产采集**成功且重放验证**仿真专家轨迹，联合微调π0.5，不用真机对象轨迹、不做对象专项适配。20次/任务/域：关笔记本 sim100%/real60%（20/20、12/20），关微波炉85%/40%（17/20、8/20），开微波炉65%/35%（13/20、7/20）；等权83.33%/45%，共 50/60、27/60。具体数字由官网Fig5替代文本与论文试验次数核对。作者“0→近100%”是代表任务**仿真专家轨迹采集**和默认关节参数对比，不是真机策略成功率；未报告训练轨迹总数/控制频率数值。无代码、权重、完整资产集、转换器或policy公开，无法复现实验。

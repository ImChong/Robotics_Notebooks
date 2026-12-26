# Spatial Coding First Exam: Evaluating Native Spatial Coding of VLMs in Metric Space

- **类型：** paper
- **作者：** Wanshui Gan、Jinghao Yan、Kaixu Chen、Xinyu Lian、Qiao Yu、Junjie Liu、Jinlong Jiang、Yingxiang Xu、Xueyuan Wei、Yixuan Yang、Xudong Xu、Peizhou Cao、Tao Lu、Linna Yin、Zhaoyang Lyu、Tianfan Xue、Bin Zhao、Chunhua Shen、Weinan Zhang。
- **原文：** <https://arxiv.org/abs/2612.39846>
- **版本：** [arXiv v1 HTML](https://arxiv.org/html/2612.39846v1)（2026-12-23 UTC，31页含补充）
- **项目页：** <https://ganwanshui.github.io/Spatial-Coding-First-Exam/>
- **代码：** <https://github.com/GANWANSHUI/Spatial-Coding-First-Exam>
- **核验日期：** 2026-12-26
- **通读：** 已完成
- **核对范围：** HTML 1–6节、三主表与9图题、附录A–G（A1–A4、B1–B3、C1–C2、G1，6附图题，三示范prompt、度量公式、真实实验记账及引用目录），项目站文本和核心评测程序、原始120结果行；主图3/4/6等图像内未逐像素重读，数值取正文与官方表格及CSV。未调用模型、未重跑Blender/真实机器人。
- **对应详情：** [Spatial Coding First Exam](../../wiki/entities/paper-spatial-coding-first-exam.md)

## 核心数据与限制

- 120真实target（KITTI2015、nuScenes、ScanNet、ScanNet++、YCB-Video、GraspNet各20），40道路/室内/桌面；每target储存4辅助，共600 RGB。四profile：单RGB无标定、单标定、标定三视窄/宽baseline。所有同target与mask，不用真深度、语义、外部感知/生成模型、检索资产或RGB贴图；场景原点target OpenCV光学坐标（右下前），米，估计内参和最后有效可执行Blender程序，盲评。
- G1 baseline窄/宽(米) KITTI .706/1.416、nuScenes .872/1.995、ScanNet .153/.345、ScanNet++ .155/.415、YCB .044/.087、GraspNet .059/.177。KITTI官方stereo、nuScenes单LiDAR sweep、ScanNet RGBD、ScanNet++ mesh射线、桌面RGBD；nuScenes/ScanNet/ScanNet++ 60场AI辅助语义+人审，桌面48类（47目标类+背景0并忽略255），道路19/16类，室内20类，语义分组不等价原始实例。
- 每数据集Depth/RGB场景算术均值，mIoU先汇聚混淆矩阵；G=.5*(δ1+1/(1+AbsRel))、S=mIoU、A=.5*(clip SSIM+clip(1−LPIPS))，Overall 100×六数据集等权(0.5G+0.25S+0.25A)。δ1严格比值<1.25，无效预测计失败/epsilon1e-3，不拟合GT尺度；3D PE/CD只对共同可见有效像素（各自K），不计入Overall，缺失可能降低3D误差，配合coverage看；CD最多8192同像素抽样seed2026。95% CI 10,000 stratified matched-scene bootstrap。
- GPT-6.3 Astra Max Overall79.51，AbsRel.0824、δ1 92.95%、mIoU68.34%、SSIM.5473、LPIPS.2617、3D PE1.155m/CD.373m/coverage99.9414%；DA3 Nested GL-1.1同120 .1615/74.08%，相对误差降低48.95%、δ1 +18.87pp；UniDepthV2驾94.4%/室内97.6%更高（Astra86.7/95.2）；桌面Astra96.9%。另四专模无标定，Metric3D v2有K。不是实时深度网络、未排除预训练数据重合。
- Astra Max per-dataset Overall KITTI75.07、nuScenes71.29、ScanNet84.45、ScanNet++80.67、YCB81.11、GraspNet84.46；3D PE分域2.157/4.322/.150/.161/.119/.022m，20m与0.5m同10%相对误差的绝对误差不同。GPT-6 Astra High→Max Overall56.64→68.14、δ1 53.4→73.6%、mIoU51.2→62.3%，API估价0.81→5.82美元。GPT-6.3 1.115M记录tokens、78.9min/场、估价$10.87（若按长上下文$11.94），100/120完整记录，168次未知usage；价格历史快照不作现价或吞吐。
- 同一GPT-6 Astra High、同120 target标定条件 δ1 60.3→71.3→75.5%，AbsRel.301→.208→.184；wide−narrow +4.2pp CI[.7,7.9]；GraspNet 5.9→46.1→81.0，ScanNet++窄76.6高于宽70.7；mIoU52.2–53.6、LPIPS.482–.489不一致提升。无标定仅描述参考，非受控比较。生成中位5.8/6.7/6.9min，tokens52.3/75.5/78.1k。
- 尺度单图本质不唯一。代码中相机高、椅高、桌高、纸盒宽作为先验“尺”，例如平面射线交点 X=d*r/(n·r)；杯底至相机垂向.480m，台面假设高5cm导致深度缩短约10.4%；GraspNet整体缩放从.368到.398m不改变投影。这是代码里的可审查假设，不是读取模型内在思维或测到真尺度。
- Sim2Sim2Sim独立于120场景：CARLA、AI2-THOR、RoboTwin/SAPIEN每域5场景×3试验×4条件=180；RGB direct、RGB reconstruction、depth-assisted reconstruction、Native GT Oracle。重建与oracle需要规划接受且原sim重置回放成功；所有失败计入，直接规划仅执行。RGB→深度辅助道路12→14/15，房间5→9/15，桌面5→7/15；绝对误差下降但桌面近完美深度(AbsRel.00199/δ1 99.94%)仅7/15，Oracle14/15。R3窗外AbsRel.0223→.0091但全mask .0231→.0267；两者诊断回放3/3，RGB规划不通过所以端到端0→3/3，非成功数简单等于回放。
- Franka 3任务两个标定640×480 RGB（外部/腕），固定方案9次执行前调用，执行中0；橙107923 vs online22calls 218333 tokens，双水果173101 vs 26calls321762（−46.2%），两者成功，倒液固定306717成功，online 11calls93606及26calls234362均失败；橙有一次usage未记录。倒液是水+普通量筒、下方抓持避免挡住口；不是高可靠率或实时控制频率结论。
- 静态场景不含关节/铰接约束，实体实验规模小；无完整规划真机代码公开证据，未验证任意场景/隐藏几何/安全。预算未测原文所列Fable两版本。

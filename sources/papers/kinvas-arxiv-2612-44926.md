# Kinvas: Grounding World Action Models with Kinematic Canvases
- **类型：** paper
- **论文：** https://arxiv.org/abs/2612.44926v1 · https://arxiv.org/html/2612.44926v1
- **项目：** https://wrchen530.github.io/kinvas/
- **作者：** Weirong Chen、Duncan Frost、Henry Howard-Jenkins、Stefan Popov、Oscar Mañas、Hauke Strasdat、Hanzhi Chen、Lingni Ma、Daniel Cremers、Jakob Julian Engel、Yawar Siddiqui
- **机构：** Meta Reality Labs Research、慕尼黑工业大学、Munich Center for Machine Learning
- **日期：** 2026-12-28 提交
- **核对范围：** v1摘要、正文§1–5（式1–7、表1–5及图注）、参考文献、附录A–E（附表S1–S3及图S1–S9图注），作者项目页正文及开源状态；图片/视频未逐帧检查，未跑训练。
- **通读：** 已完成

## 方法
相机画布以 base frame 3D点 C_cam=R normalize(K^-1 [u,v,1])+T，每像素单位射线点；本体画布由已知URDF、关节状态FK+光栅化获取沿单位射线的距离 D，P=D R d+T，机器人表面点同底座坐标同编码。合并后 z=D（机器人）、z=-λ（背景），λ=0.4m，背景点不是真实环境表面/深度；默认仅渲染夹爪避免全臂覆盖相机射线。静态视图以FK夹爪位置（法兰前0.17m）投影裁剪0.7比例、252×448像素，再resize；更新K'并直接渲染，腕视图不裁。附录编码中心(0.478,-0.0356,0.1962)m、s=0.8，1/2 tanh+1/2 为[0,1]；正文称映入VAE[-1,1]，没有代码不能确认后续缩放。

Cosmos3-Nano 冻结 reasoner/VAE，新增模态嵌入，共用视频投影/位置/噪声；RGB、Kinvas、动作同步 flow matching，权重1:1:1，同位未来token dropout0.3。DROID选34,198/65,609 PointWorld恢复外参成功episode，同筛选与重采样，1当前+4未来帧 stride8、32×8动作用7关节+夹爪；RoboTwin 32×14动作，头+双腕。DROID 10k迭代 batch2048，RoboTwin30k batch1024，32 H100约2天；DROID4步/RoboTwin10步。真实Franka15Hz，执行32步块前16；A100 BF16预热后均值0.78s，官方Cosmos3 3.06s但CFG、视频stride、解码GPU不同，不是严格等配置加速。

## 结果
RoboLab-120同数据RGB-only 27.7→44.5%（120×10次），REALM 56→68%（10×10）；RoboTwin仅clean训练每任务50示范，50任务×每设置100次，83.5→90.2 clean、59→68.2 random；官网隐含限制：这组RGB-only另有增强/token dropout差异，不应完全归因单模块；全数据90.58→93.06 clean、90.76→93.28 random。真实零目标环境数据Franka匹配初态盲评每策略27回合，五任务等权平均82% vs RGB-only39.3%、π0.5 40%、DreamZero34%，非简单用27乘82%倒推总成功数。单相机扰动测试四项RoboLab、每项15默认+60随机配对，480相机位置，默认Kinvas98.3/RGB95%，随机88.8/65%；部分任务经早期结果选择，描述性非全任务统计。RoboLab组件：27.7→32.0相机/33.0本体/31.8裁剪/39.3双画布/44.5全部，condition only37.8、predict only34.8、双用44.5，full-arm41.5 vs gripper44.5。附录A一致性仅定性；真实两种空间困难布局每设定5次。语义失败仍存在、依赖标定与URDF、双视觉token成本，未来可轻量融合。
- [项目页归档](../sites/kinvas-project.md)
- [wiki](../../wiki/entities/paper-kinvas.md)

# WorldBind: Explicit Correspondence Makes 4D Composition Easy

- **类型：** paper / 4D video generation
- **作者：** Jiahan Zhang、Shaoteng Liu（Adobe项目负责人）、Tianyu Wang、Chongjian Ge、Soo Ye Kim、Yijun Li、Yuqian Zhou、Zhifei Zhang、Haodong Li、Zhe Lin、Anand Bhattad。
- **机构：** Johns Hopkins University、Adobe。
- **原文：** [arXiv:2612.11686v1](https://arxiv.org/abs/2612.11686v1) · [PDF](https://arxiv.org/pdf/2612.11686v1)，2026-12-07。
- **项目：** https://worldbind.github.io/
- **核对范围：** 2026-12-30 通读 v1 33页文本（主文§1–5、参考文献、补充A–I及S1–S8表；含评分prompt与社会影响），SHA256 6a79e065e5d2f32bc4a4118208890b76a9b2e81a392d2c55391ab181056a0905；项目页HTTP200，代码区显示 notify me，暂未核实原始LoRA、Blender add-on、训练源码及数据包正式发布，不能把项目页视为可执行模型。
- **通读：** 已完成

## 表征与训练
- 从单目视频 ViPE v1.2.0 + DA3-Giant（120帧窗/60重叠）或VGGT-Ω估深度/相机，SAM2+CoWTracker分割跟踪（16fps/49–300帧、每16帧query/每2像素种子、可见性×置信度>0.1），以首相机为世界坐标系反投影。输入文本+R组RGB/XYZ参考图和RGB/XYZ两条guide视频。静止点在统一坐标中归一化颜色；移动部件使用局部近刚性 motion handle，高斯中心编码当前坐标，环通过2D affine回映出生帧坐标并用固定双色边界标ID，视角过滤掉不可见背面。全样本两阶段坐标归一共享，不是全局跨样本metric标定。
- Cross-time reprojection 由其他时刻的观测投影到目标帧，静态anchor与handle anchor实际独立采样，排除动态物体周围箱子；1–5静态anchor，按时间选1–2；随机handle预算1–8、存活概率0.7，参考图共同裁切/增强、XYZ保持坐标，随机块遮盖RGB而保留XYZ，避免直接复制target像素。原视频为监督，不需成对编辑视频/人工控制标注；并非动作条件物理模拟器。
- 冻结MiniMax-H3 VAE/Qwen3-VL/其余模型参数，50单流DiT块，rank64 LoRA在attention/FFN；语义/参考两组CFG目标 cS4.5 cR4.0，shift10偏向高噪声，低于0.15未shift噪声用原guided输出。音频空latent/no loss。约23万SpatialVID-HQ +10万OpenVidHD；32A100约5天，4阶段3200/1600/1000/3000=8800更新，全局batch32，guide352×608，target 480×832→640×1120→768×1344，73–192帧。前期LoRA决定布局相机与运动、后期关闭LoRA使用预训练H3仅RGB参考/可选源视频；密控最优k/N 0.4–0.5，稀疏多参考与长时域0.3。
- Blender作者系统用MoGe-2/SAM3、VGGT-Ω/点跟踪把素材提升至点云，GPT-6 Astra通过MCP+自制add-on编辑局部handle和相机关键帧、用户可审阅。渲染guide后模型补全非导引部位；镜头/运动可组合。Bullet-time用暂停source clock并保持target相机时间变化（补充D示例，不在六项定量评测中），不是物理时间真能停止。

## 六类任务与评测
- I2V Mixed-137（37 DAVIS+100混合视频），共同轨迹，EPE 6.67 px vs GenCine7.21，PCK@1% 0.855 vs0.817；相机误差由VGGT-Ω恢复而非真实计量（单目尺度对齐）。去XYZ EPE8.41/去RGB8.97/无cross-time 16.38/无两阶段7.84；无cross-time采用inpainting式target-frame遮盖，不是只改变一项数值。
- Camera retargeting 大20条70–360°，小77条5–117°；大视角 RPE-R 0.47° vs Holo4D14B2.55°，ATE0.359（归一化，非米），小视角 RPE-R0.257°、ATE0.327；统一源和路径、各方法原生输入，多种分辨率帧数经49帧重采样比较。
- 13编辑/9视频：Gemini 3.8 Flash视觉质量3.91、文本3.86、动作合理性3.32（1–5）；后四类无真值视频、每例两seed各5次VLM评分。动作重组10例、多参考11例，WorldBind多参考场景一致3.89，Seedance2.0 3.63；视觉质量3.91低于Seedance4.08，不是每个维度领先。长片PROWBench10例一致性3.59 vs Seedance3.07；主文称20秒，补充E.6实际481帧/16fps=30.06秒，192帧每段、39帧重叠，重生成后丢弃重叠、以同一4D authored scene作显式记忆；保留协议差异。不是实时自主探索。
- 人评20名（36比较、两份18题问卷、保留部分答卷）总体偏好对H3 73.6，对Seedance2.0 58.5（平局半票，非成功率）。
- 4 GPU五个多参考例（baseline共享1次），640×1120/124帧/30步：8.02→3.95s/step、2.03×，约118.5s去噪（不含资产建模与全链路，不是FPS）；Agent估算API$7.08→$5.42，23.4%下降，非独立账单。多参考前景R-PSNR17.83 vs Seedance11.86，R-LPIPS0.291 vs0.507。

## 局限
生成像素的运动合理性与真实碰撞、接触力、可执行机器人控制是不同判据。单目重建/遮挡、稀疏控制及补全先验决定质量，作者提供演示，尚未公开确认复现实现，双阶段仍秒级每step。生成真实人物新动作存在滥用与授权风险，论文补充I明确指出训练视频可能包含未明确同意此用途的人。

# Scaling Versatile 3D Assets Editing with a Million-Scale Dataset

- **作者：** Badi Li、Tianxin Huang、Yu Zhou、Wei-Shi Zheng、Yi Ma、Shenghua Gao
- **机构：** 香港大学、深圳河套研究院、上海创智学院（Shanghai Innovation Institute）、中山大学
- **原文：** [arXiv:2609.34271v1](https://arxiv.org/abs/2609.34271v1)（2026-09-28）· [PDF](https://arxiv.org/pdf/2609.34271v1)
- **核对日期：** 2026-12-24
- **核对范围：** 32 页完整论文 §1–8、参考文献列表、附录 A.1–A.6、Fig. 1–16 图注与正文及 Table 1–14；未逐篇通读被引论文，未运行作者评测。[官网](../sites/alchemy3d.md) 与[源码/开放材料](../repos/alchemy3d.md) 分开核实。未查到该论文 ICLR 2027 官方录用记录，不写成已录用。
- **通读：** 已完成

## 核心证据

1. §3/Fig.2：1,249,862 个唯一资产、1,382,596 编辑对、7 类（添加、移除、替换、局部/全局外观、动画、分割）；动画下采样至 200k、分割留作下游，统一训练实际 825,040 对。不是每一种都用了全部 138 万对。
2. A.2 数据构建：公开数据渲染/合成图片，Qwen3-VL 生成指令，FLUX.2-Dev-Turbo 生成目标图，TRELLIS.2 重建并记录采样轨迹；增删以含目标物一侧作为重建起点，Rex-Omni/SAM3 找二维 mask、SegViGen 反投至3D，添加反转构建对。替换使用 FlowEdit 差异只估计 edit mask，而非最终生成。每步将不可编辑区域替换为原轨迹对应潜变量，式(7)。外观局部保留 sparse structure，仍允许 shape/PBR 改变；全局外观不需要 mask。动画取同资产不同帧或 SAPIEN 关节模拟后采样；8固定视角 DINOv3 相似最小值筛选；分割用黄金比色相间距为部件着色，8随机视角平面色图，结构来自 PartNet/PartNeXT/PartVerseXL。Qwen3.6-27B 复核与改写。
3. §4/Fig.3：将 source token 和被噪声污染的 target token 拼接，自注意力联动，条件图像 DINOv3 / 文本 Qwen3.5-2B + projector / 另实验 FLUX.2 编码 PBR，交叉注意力加入。三阶段 sparse occupancy → shape SLat → PBR SLat；标准 OT flow matching 速度场监督。MeanFlow 连续 flow map 加额外时刻 r、中心差分估计导数，再 on-policy DMD + MeanFlow 损失（取代 DMD2 对抗损失）；Turbo LoRA rank256，Segment rank96，只在蒸馏阶段训练 LoRA。
4. Table 8：Base 三阶段依次 62.5k/65k/65k steps、batch 192/128/128、各16×H200，约83.33/133.61/162.50 h；MF/Turbo 各用24×H200。Segment 只 Stage3、8×H200；非消费显卡可直接完整训练证据。
5. §5/A.3：GEdit3D-Bench 来源为新合成 Hunyuan3D V3.1 及近期 Sketchfab 资产，21语义类别，Gemini-3.5/ HunyuanImage3.0 指令与目标编辑图，Gemini/GPT-5.6-Sol 与人工复核。2,100 对（add/remove/local各400，replace/global/animation各300）。10固定渲染视角，质量、美学、多模态相似性及 Gemini-3.8-Flash 评分：SR 二值，IF/IP/VQ 1–100；不把生成目标网格作为唯一真值。论文抽400给 MLLM/24 名9机构参加者，每人50题；发布小表为420，不能混算。
6. Table2 仅增删替换：Base 89.55% MLLM SR，Turbo 88.18%，Nano3D 51.14%、3DEditFormer 58.90%、PartFlow 55.50%；Base 人偏好70.7%，Turbo 未测；单H200十例平均**采样时间**5.202→1.231s（4.23×），不含完整资产输入/编码、输出网格优化/GLB导出等独立验证。Table9 appearance 弱：base local/global 54.4/28.3%；Turbo 61.3/50.0%，不宜用结构编辑均值代替。Table3 Eval3DEdit 按任务不同对比支持范围；Table4其他 benchmark 参考对齐好但 Table11/13 与单重建目标的几何/像素相似指标更差。
7. Table6：文字 Instruct 在 GEdit3D-Bench 45.67% 对 Steer3D 12.37%；Table14 agentic 选视角+2D编辑后再图像条件，global 6.7→50%，remove 75→72.5%，非每项更优。Fig.10 复杂指令分原子编辑循环仅展示。Table5 Flux 外观更忠实的作者定性判断，并非所有评分更高。Table7 PartObjaverse-Tiny Segment 1/2/4/8视角 mIoU 63.10/65.23/66.98/68.70，SegViGen53.49；LoRA 单视角初始化 61.10。分割是视觉部件，不是可操作关节物性。
8. A.6：VLM 左右识别和筛选不完美；几何编辑占比导致外观任务冲突。动画是姿势变化的配对编辑，未证明输出物理可执行 rig、碰撞约束、关节轴及限位或机器人控制。

- 对 wiki 的映射：[Alchemy3D](../../wiki/entities/paper-alchemy3d.md)

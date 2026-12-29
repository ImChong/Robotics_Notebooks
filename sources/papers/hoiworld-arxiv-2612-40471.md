# HOI-World: Joint Video and 4D Geometry Generation for Hand-Object Interaction

- **论文：** [arXiv:2612.40471v1](https://arxiv.org/abs/2612.40471v1) · [PDF](https://arxiv.org/pdf/2612.40471v1)，2026-12-24。
- **作者：** Shaocong Dong、Lihe Ding、Feiyu Yao、Chenxiao Yang、Li Yi、Dan Xu。
- **机构：** 香港科技大学、香港中文大学、上海交通大学、上海期智研究院、清华大学。
- **核对范围：** v1 PDF 16 页，正文 §1–5、图1–11、表1–2、LLM 使用声明、参考文献、补充 A–D；作者项目 HTML。未找到官方代码、权重和数据下载链接。
- **通读：** 已完成
- **项目：** https://hoiworld4d.github.io/

## 核读要点

- 输入首帧 RGB、首帧手物几何和文本，不是仅图像。数据集用标注 mesh；野外由 HaMeR 手、MoGe-2 深度/内参、GPT-6 Astra 物体模板并与图像/深度对齐。每帧8192点，每点9维（当前 xyz、初始对应点 xyz、实例3维标记）；标记扰动训练。
- CraftsMan3D VAE 将每帧编码为1024×64 latent，解码 occupancy 及六通道 canonical/marker，64³ coarse grid 占据单元再4³局部细化；损失 occupancy/坐标/标记/KL 系数1/5/1/1e-4。Wan2.2-5B 41帧，每4帧一个几何步骤，几何 token 投影后与视觉 token 拼接，同一 DiT flow matching；两个 VAE 与文本编码冻结，DiT+投影微调。首帧几何无噪声且时间编码τ=0；推理50步 CFG3.5。VAE16 A100两天、DiT32 A100十四天。
- 实例点对初配准刚体位姿+point-to-plane ICP+跨帧平滑；MANO 每点初始坐标投影到最近三角形，用固定面索引、重心权重形成可微 anchor，Adam 拟合全局轴角 r3、关节 θ45、平移3及轻姿态正则；不是直接生成机器人关节控制。
- HOT3D/TACO 官方拆分，Qwen2-VL 标注文字。TACO接触状态 IoU 75.10/67.85/49.30/24.15%，IV 4.92/3.73/4.56/4.88 cm³，SyncDiff 对照73.00/70.94/43.22/26.70%、6.64/3.81/4.02/7.73；论文说5/8而表中对生成基线逐列核算也是5/8，非每个指标最佳；其余基线取既有论文，条件额外观察当前图和几何并不相同。w/o video 在Test4 CSIoU24.85%高于完整24.15%；直接生成参数表现较差。
- 表2 VLM100 cases，按单标准问3次多数票；完整模型 NP/KP/SC/VGC 79/76/74/75%，人工77.1/74.3/69.3/76.4%。论文正文称14人各评10项（140次指派），附录D称140 cases且每项至少3人，计数口径有冲突，无法确认独立评审数；不要当作物理引擎/闭环成功率。
- 仅刚体，非可变形或关节物体，41帧且几何每4帧，不约束真实物理，仍有穿透；训练高成本；野外首帧估计错误传入生成。未报告机器人执行。

[独立知识页](../../wiki/entities/paper-hoi-world.md)

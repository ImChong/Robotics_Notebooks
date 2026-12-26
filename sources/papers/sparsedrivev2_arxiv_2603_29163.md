# SparseDriveV2: Scoring is All You Need for End-to-End Autonomous Driving

- **类型：** paper
- **作者：** Wenchao Sun、Xuewu Lin、Keyu Chen、Zixiang Pei、Xiang Li、Yining Shi、Sifa Zheng（清华大学、Horizon Continental Technology、Horizon）
- **论文：** [arXiv:2603.29163v1](https://arxiv.org/abs/2603.29163v1) · [PDF](https://arxiv.org/pdf/2603.29163v1)，2026-03-31；仓库公告 2026-06-26 ECCV 2026 接收。
- **核对范围：** 2026-12-26 阅读 v1 20 页全部 §1–5、式1–32、表1–6、参考文献及附录 A–B（含失败场景图注），并核对 GitHub main / bench2drive 的官方文档与关键代码、Hugging Face 模型卡和文件树；未运行 CARLA/NAVSIM 或完整模型。
- **通读：** 已完成
- **代码：** https://github.com/swc-17/SparseDriveV2
- **权重：** https://huggingface.co/wenchaosun/SparseDriveV2

## 原文核对

- §3：将轨迹拆为空间固定间隔采样的 path 和时间固定间隔采样的速度序列。速度为相邻位置欧氏距离除以 Δt；累计距离沿 path 插值还原轨迹。训练数据分别 K-means 得到 1024×256=262144 候选，较8192为32倍。独立粗评分（path/velocity），两层筛 128×64、20×20 (NAVSIM v1) 或20×10(v2)，再联合特征与场景 deformable aggregation 评分。并非动态轨迹生成。
- §3.5：path 距离为带 mask 的平均平方位移，velocity 为 L1，trajectory 为平方 L2；各自 softmax 负距离软标签 CE；规则教师子指标 BCE（NAVSIM），预测子指标加权选 argmax，不是在线规则求解或保证安全。
- Table 1 Hydra-MDP L20 48GB scaling：1024/2048/4096/8192/16384 anchors 的 EPDMS 85.02/85.80/86.33/86.78/87.35，训练显存 9531/11451/15513/23261/38877 MB，32768 OOM。
- Table 2–3：NAVSIM v1 PDMS 92.0；v2 旧 bug 口径 EPDMS* 86.7、修正口径 90.1（DiffusionDriveV2 85.5/87.5）；不同口径不混用。1192训练场景、136评估场景，NAVSIM 非反应式仿真评估，不是真车闭环。
- Table 4–5：CARLA Bench2Drive 220线路、44交互场景，Driving Score 89.15，成功率70.00%，五类能力均值67.67（合流66.25、超车75.55、紧急制动75、让行50、交通标志71.57）；无真实道路测试。
- §4.2：NAVSIM 50m 空间范围、1m采样，4s时域0.5s采样，三相机256×512、ResNet-34、8 L20、batch128、10 epochs。附录 A 明确 Bench2Drive 为 15m、3s、六相机256×704、ResNet-50（与摘要/README省略条件不同），16 L20、batch96、100 epochs感知然后10 epochs联合训练；无 metric supervision，模仿学习。附录 B 展示路径更平滑、效率与意图，并明确导航决策失败案例。
- Table 6：512×128→1024×256 EPDMS 88.7→90.1；MHA无 reconditioning 87.7、MHA有89.9、DFA无89.9、有90.1。不能推定所有场景静态词表优于动态生成。

## 对 wiki 的映射
- [SparseDriveV2](../../wiki/entities/paper-sparsedrivev2.md)
- [源码和模型](../repos/sparsedrivev2.md)

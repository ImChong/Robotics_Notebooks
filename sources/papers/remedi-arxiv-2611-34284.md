# ReMeDi: Single-Image PBR Material Estimation via Reparameterization between Metal and Dielectric Hypotheses

- **类型：** 论文
- **原文：** [arXiv:2611.34284v1](https://arxiv.org/abs/2611.34284v1)（2026-11-25）；[HTML](https://arxiv.org/html/2611.34284v1) / [PDF](https://arxiv.org/pdf/2611.34284v1)
- **作者：** Fan Fei、Xin Huang、Yixin Zhu、Jiawei Lu、Xin Yang、Jinglin Liang、Ruining Tang、Yifei Feng、Boxin Shi、Chunchao Guo
- **机构：** 北京大学（PKU）、腾讯（Tencent）、南京大学（NJU）；官网标注 Fan Fei 1/2、Yixin Zhu 2/3，其余除 Boxin Shi（1）均为 2。Boxin Shi 与 Chunchao Guo 通讯；两位学生于腾讯混元3D实习期间开展工作。
- **项目：** [官方项目页核查](../sites/remedi-project.md)
- **原文许可：** arXiv 标注 CC BY 4.0；不外推为模型、数据或软件许可。
- **核对范围：** 2027-01-02，直接取得并通读 v1 HTML 全文 §1–5、公式1–12、表1–6、图1–16说明、附录 A–E；核对官方项目页方法、定量表和开放入口。未运行模型或真实机器人。
- **通读：** 已完成

## 关键摘录与证据

- §2–3：金属度决定基础色是漫反射还是镜面反射颜色；分别训练全介电与全金属假设下的基础色及粗糙度，再逐像素按独立金属度预测混合（公式3、11）。中间金属度表示亚像素混合覆盖，不代表一种新物理材料。各假设采用冻结 DiT/VAE/VLM 底座及互不共享的 LoRA；每个 16×16 token 只在其前景纯度超过0.9时按线性权重监督，金属 GT >0.8、介电 <0.2。金属度支路另加小噪声时的近二值惩罚；对中间值不施加此惩罚。
- §3.5、附录C：1024×1024，约95k资产，24张H20，每支路30k迭代，LoRA rank64、AdamW 5e−5，500步 warm-up，SP2，二值损失权重0.3。每支路20采样步，单GPU三路总约60秒；非在线机器人控制。背景仅保留轮廓及周围一圈 token，解码前以对应条件 token 填回。
- §4、A–D：SynTest 365个对象，每对象一视角一输入光照，留出365+49重复资产=414个ID；72个重光照帧/对象，各方法共享真值法线同渲染器，非物理/几何精度指标。WildTest 无真值，仅定性，法线由MoGe-3估计。主表基础色 PSNR 21.33 vs SuperMat 18.47 dB；重光照22.34 vs19.60 dB；金属度0.197 vs0.266 RMSE；粗糙度0.170 vs0.191 RMSE。金属区金属分类准确率79.1%，低于SuperMat82.2%及Marigold93.6%；不能把总体表的领先外推至全部子集。
- 表4/6：512分辨率、10k迭代、4倍 batch；B/C/D共享同一金属度预测。D相较C总体重光照20.90 vs19.81 dB，金属区18.76 vs17.18 dB；说明固定金属度仍可改善基础色解释，不等同于所有像素金属度正确。
- 口径核对：主文称80张<1%金属，附录A更具体地列80张无金属、99张<1%；以两处差异显式记录，不混用。主文LPIPS相对降幅57.6%，按表3显示的0.094→0.039计算约58.51%，不能用舍入后的表格精确复原该宣称。同样，粗糙度 RMSE 0.191→0.170 按表下降10.99%，主文称10.5%。不同基线采用各自默认分辨率和采样预算（SuperMat 512、单步），非同计算量比较。

## 对 wiki 的映射

- [ReMeDi 论文详情](../../wiki/entities/paper-remedi.md)

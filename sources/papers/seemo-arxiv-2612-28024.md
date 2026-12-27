# See as I Move, Move as I See: World Modeling with Human Motion

- **论文：** [arXiv:2612.28024v1](https://arxiv.org/abs/2612.28024v1) · [PDF](https://arxiv.org/pdf/2612.28024v1)
- **日期：** 2026-12-17
- **作者：** Jungbin Cho, Minsu Kim, Yiming Huang, Jiho Park, Sihaeng Lee, Seung Hwan Kim, Jinhyung Kim, Lingjie Liu
- **机构：** 宾夕法尼亚大学、延世大学、韩国科学技术院（KAIST）、卡内基梅隆大学、LG AI Research
- **项目页：** https://lgai-research.github.io/SeeMo/
- **核对范围：** v1 PDF 17页，正文第1–6节、参考文献与补充第7–12节（损失、训练、评测、基线、效率与失败案例）；项目页另见 [归档](../sites/seemo.md)。未运行模型、独立复现实验或观看全部视频。
- **通读：** 已完成

## 核心内容

将两个独立预训练生成器连接起来：Cosmos3-Edge（4B MoT，Reasoner + Video Generator，先在 NymeriaPlus 做 LoRA/投影适配）与基于 BONES-SEED/NymeriaPlus 预训练的7层 Transformer Motion Generator。后者使用冻结 Reasoner，预测干净动作 x0，283D SOMA-30 表示：270D 局部位置/6D旋转，9D canonical frame 相对变换，4D 足接触；另有 30×3 中性骨架形状。x0特征 MSE 加关节、时序、接触、脚速度和脚高损失（辅助权重1、5、0.05、1、10）。桥接时仅训练7个 VMB（每第4视频层，4–28），模态独立 Q/K/V/O、归一化、16×128 heads，零初始化门控残差；25时间组：首 latent 对首动作，之后1 latent 对4帧，组内双向联合注意力，形状 token 不参与桥。V2M 保持视频清洁仅加噪动作；M2V 保留首帧和干净动作，未来视频加噪；各50%，桥训练无相机轨迹或文本条件。训练前视频适配用相对相机轨迹，不能说整个训练从未用轨迹。200k 更新、batch32、AdamW、peak LR 2e-4；视频预适配200k、rank16。97帧20fps、256×256；112,503训练窗（151.6h），11,677测试窗（15.7h）、71留出录像。补充§9的 11,911 测试标注窗含重复，不能替换物理去重窗数。

## 实验及边界

表1，纯视频+形状 PA-MPJPE 5.92cm vs UniEgoMotion 真值相机+视频6.34cm（相对低6.6%），但全局 MPJPE 15.10 vs11.19cm、Root ADE13.23 vs8.52cm，不能说全指标领先。GT文本降至4.81cm PA-MPJPE、12.55cm MPJPE；推断文本在不同200k模型子集从15.83→14.50cm MPJPE（GT13.54）。表2 FVD41.00 vs EgoControl57.66（-28.9%）、直接Cosmos微调78.00；PSNR19.44，SSIM0.581持平EgoControl，LPIPS0.252比0.245差。表3消融子集1,420窗：TLG 使 MPJPE23.44→17.52、FVD76.12→67.13；联合任务优于单 V2M 的17.81，M2V 单方向 FVD63.88略好于联合67.13，双向训练不是所有指标都改善。去运动预训练 MPJPE39.83，去形状18.91。H200、BF16、相同注意力边：注意力单独前向3.59×、峰值内存最多-77.7%；batch16整体训练前后向1.38→1.14s V2M、1.38→1.13s M2V；35步UniPC采样15.67→12.94s /16.10→13.43s（不含VAE解码及I/O）。不是实时机器人控制。V2M 重建依赖形状，GT文字提供额外信息；不同人动作与遮挡场景不确定。闭环演示为合成视频→人体动作→3D场景渲染再生成，不是实体机器人实验。ReViV 16对应关节且预训练数据与测试重叠未知；其他23关节。结果均为作者报告。

## 对 wiki 的映射

- [SeeMo](../../wiki/entities/paper-seemo.md)

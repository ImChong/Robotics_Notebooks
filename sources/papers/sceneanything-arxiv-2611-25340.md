# SceneAnything: Agentic Reconstruction of Large-Scale Mesh Scenes from a Single Video

- **论文：** https://arxiv.org/abs/2611.25340v1 · [PDF](https://arxiv.org/pdf/2611.25340v1)
- **作者：** Bowen Xue、Saeed Hadadan、Fabrice Rousselle、Zahra Montazeri、Ravi Ramamoorthi、Milos Hasan；NVIDIA、University of Manchester、UC San Diego。v1 2026-11-19。
- **官方项目：** https://research.nvidia.com/labs/rtr/project/sceneanything/
- **独立补充材料：** https://research.nvidia.com/labs/rtr/project/sceneanything/supplementary.pdf
- **核对范围：** arXiv PDF 21页（§1–5、算法1、式1–4、表1–2、主文图1–5、参考文献及内附 S1–S14），官网另版补充10页（S1–S13、图S1–S8、表S1–S3及说明）；技术正文、表格、图注全文核读，未逐像素评审所有插图或逐篇阅读参考文献。官网另版补充对比和阈值表述略有区别，以明确注明的版本为准。
- **通读：** 已完成

## 原文证据与协议

1. 输入单一连续 shot，按时间戳抽帧，默认 Lyra 2（ViPE、Depth Anything 3）128帧估计相机、深度和高斯；OpenCV 数值诊断、必要时 COLMAP/GLOMAP 重解或旋转BA，低视差时锁焦距，依靠两独立尺度线索和重力对齐。相机及深度仍是可修正估计量。
2. Owner 规划并选择语义、标注邻接与支撑，Mask2Former 连续区域、SAM3.1实例、SAM2.1时序追踪；3D 点可见投票/聚类、射线平面交点、正射重采样使部件测量共享坐标。作者比较同初始掩码：密椅41→4身份切换（3.1 tracker→2.1），薄杆3.1召回0.93 vs0.75；这非普遍模型排名。
3. Owner 粗建环境并委派并行 author；每组件产出参数化Blender生成器、命名闭合mesh、标签、支撑与证据/推断记录。不得把原视频像素投影到表面。逐层 L0 区域统计食谱、L1个体拟合、L2部件拟合，默认 S1 2帧/中位占比≥0.1%，S2至少3帧1%、部件宽≥15px，官网另版默认 alpha2=m0=0；arXiv 内附版不限定这两项，由owner按族记录。L2中位可见轮廓IoU≥0.6，否则L1；作者对可分辨性仍有判断。Novel view更近时补一层、标记 inferred。
4. 组装后拟合光照、材质、支持的运动，曝光/白平衡/有界曲线固定用于候选对比。审计支撑间隙中位>3cm、跨组件三角穿透、非灯具发光、反照率0.02–1之外；涂画反射由owner看而非自动检测。移动物体轮廓中位IoU下降不得超过0.005，审计不劣于父场景。
5. 独立judge盲看参考、两个同视角渲染，交换位置复判，仅一致胜的pair进入双侧符号检验 p<0.05；控制图需为平局，主组赢且其他组不能输。事先声明物理有效性纠错是例外：同审计且不败即可保留。每组预先声明30–40对，批次4对、至少8对，剩余全组判定概率>0.95可提前停止；控制图同时偏一侧则必须全判。183份已完整比较回放提前停与完整判定一致99.1–99.6%，用66–91%评测sheet；非普遍正确率。独立判官仍有偏差：相同图66次中61次选边，官网补充称其中72%选右；不同背景18次偏向更丰富背景，在同场景渲染后反转。复用接受的generator和适用教训，不更新模型权重。
6. 100场景：39静态+20有运动的Commons片段、17生成视频、24照片/自录。21场景同跑三几何基线，成功配准Ours21/Pi3-X19/PGSR15/COLMAP12，表1仅共同配准10（4 real、6 generated）；配准旋转残差<10°，原视角输入帧、novel view与最相似输入帧DINOv3内容分数不是几何真值。

## 关键指标与口径

| 试验 | 指标 |
|---|---|
| 30场景101原相机帧 | Opus5.5直接 LPIPS0.66/DINOv3 0.55；Astra直接0.69/0.52；SceneAnything0.51/0.76 |
| 10共同配准场景 | LPIPS 0.50 vs Pi3-X0.56/PGSR0.61/COLMAP0.67；原相机DINO0.74与Pi3-X并列，新相机0.53 vs 0.38/0.31/0.27 |
| LOD消融（受规则支配像素） | fence0.64→0.55/daylily0.65→0.57/path0.70→0.58/city0.53→0.49 |
| 作者模型替换 | 14场景×2；11共同有Opus运行场景 LPIPS/DINO DeepSeek0.55/0.66、Nemotron0.58/0.60、Opus0.47/0.79；另6场景单模型全角色19h时Nemotron1/6、DeepSeek4/6，Opus owner+两开权重author各6/6 |
| 支持刚体/机构/水面动画 | 5个示例轨迹IoU0.89–0.98、中位中心误差2–13px；不是动力学真值 |
| 输出token成本（40片40=20静+20动） | 0.9–5.6M，中位2.4M（四舍五入），按$20/M output tokens估计$18–111、中位$47；排除视觉模型、拟合、渲染；未声称总费用/端到端实时 |

限制：人类重建和除水面之外非刚性运动未在主论文支持；网页滑雪者是早期扩展。不可见几何仅生成推断；视觉指标、命名、网格可编辑性、物理接触和关节控制是不同验收目标。未确认独立真机实验。论文 S7 计划发布完整 harness、工具/配置/库/记录，不代表已实现公开。参见 [官方发布资产核查](../sites/sceneanything-project.md)。

## Wiki

- [SceneAnything](../../wiki/entities/paper-sceneanything.md)

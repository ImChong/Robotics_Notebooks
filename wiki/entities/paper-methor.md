---
type: entity
project_id: methor
arxiv: "2612.28413"
project: https://yeezie6.github.io/methor/
code: https://github.com/Yeezie6/MetHoR
tags: [paper, egocentric, pose-estimation, human-video, manipulation, sjtu, sharpa-robotics]
status: complete
updated: 2027-01-02
summary: "用 TwinBox 配对截断双裁剪克服手部出画时的 Box Illusion 深度漂移，并由 CaliFlow 在截断标定误差模拟下精修与补全世界系 3D 手部轨迹。"
original: ../../sources/papers/methor-arxiv-2612-28413.md
sources:
  - ../../sources/papers/methor-arxiv-2612-28413.md
  - ../../sources/sites/methor.md
  - ../../sources/repos/methor.md
  - ../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md
related:
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../concepts/motion-retargeting.md
  - ../overview/embodied-ai-year-end-39-projects-technology-map.md
authors:
  - "Yiqing Wang"
  - "Congsheng Xu"
  - "Dongping Chen"
  - "Yi Yang"
  - "Ziheng Xi"
  - "Xiangcheng Liu"
  - "Wei Xiao"
  - "Mingzhe Ye"
  - "Wenchao Yue"
  - "Qi Zhang"
  - "Zhisheng Zheng"
  - "Haonan Wang"
  - "Xiaokang Yang"
  - "Zhijie Deng"
  - "Yao Mu"
---

# MetHoR：第一视角手部出画时的度量 3D 运动重建

[arXiv:2612.28413v1](https://arxiv.org/abs/2612.28413v1) · [项目页](https://yeezie6.github.io/methor/) · [仓库（占位）](https://github.com/Yeezie6/MetHoR)

> 署名核对（2027-01-02）：[arXiv:2612.28413v1 作者元数据](https://arxiv.org/abs/2612.28413v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

通过 TwinBox 双裁剪截断监督消除手部出画导致的「框大小幻觉」（Box Illusion），再用 CaliFlow 在世界系中精修边界误差并补全出画空窗的度量 3D 手部运动重建管线。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RTE | Root Translation Error | 相机系下腕部三维平移误差（mm） |
| W-MPJPE | World-space Mean Per-Joint Position Error | 世界系对齐后每关节平均位置误差 |
| MANO | A Hand Model with Articulated and Non-rigid Deformations | 参数化人手网格与 21 关节模型 |
| FAcc | Frame-level hand-presence Accuracy | 端到端视频中手部存在检测准确率 |
| VO | Visual Odometry | 恢复头戴相机 6-DoF 位姿的视觉里程计 |

## 核心信息

| 项目 | 说明 |
|------|------|
| 论文标题 | MetHoR: Metric Hand Motion Reconstruction from Egocentric Videos |
| 机构 | 上海交通大学（SJTU）、夏帕机器人（Sharpa Robotics） |
| 版本 | arXiv:2612.28413v1（2026-12-17） |
| 输入 / 输出 | 单目第一视角 RGB + 已知内参 → 相机系与世界系度量 3D MANO 网格与 21 关节轨迹 |
| 开源状态 | 待发布（GitHub 仓截至 2026-12-28 仅含 `README.md` 与 `assets/`） |

## 为什么重要

头戴相机多为广角鱼眼镜头，经针孔校正（如 60° FoV）后 HOT3D Aria 上完整可见手帧比例由 82% 骤降至 20%；7 个等权数据集切片平均 27% 标注手帧至少一关节出画。裁剪框回归器在手接近边缘时把「框变小」误判为「手变远」（Box Illusion），导致 HaWoR 与 MINT 的中位腕部深度误差在低可见度下翻倍，直接污染灵巧操作策略的动作监督。

## 核心原理

1. **Box Illusion 几何分析**：近似正对相机的手部深度 $z \approx fS/u$。当边缘截断收紧可见框 $B_{\text{vis}}$ 时，归一化尺度和 $b_{\text{box}}/f$ 同时变化，即便手指 2D 重投影完全贴合，腕部仍可沿视线射线漂移数十至上百毫米。
2. **召回优先检测 + SAM 3.1 补全**：放宽 WiLoR 检测阈值并按左右手 IoU 链接轨迹，缺失的边缘片段用 SAM 3.1 视频手部 masklet 补齐。
3. **TwinBox 截断监督**：从 SAM 3D Body 初始化（DINOv3 + 射线 Fourier 编码 + CLIFF 框特征），对自然截断手同时取可见框 $B_{\text{vis}}$ 与全关节框 $B_{\text{full}}$ 两份裁剪，共享同一完整 3D 目标（含出画关节）；推理阶段仍仅输入单裁剪。
4. **前景掩蔽世界系提升 + CaliFlow**：掩蔽运动手像素后用 MegaSaM + MoGe-2 恢复度量相机位姿，将双手关节升至世界系。双向 Transformer 残差 rectified flow（CaliFlow，支持 $\tau=0$ 单步推理）基于线性插值基线 $b$ 预测修正残差 $\hat{r}$；训练使用随出画比例 $\eta(t)$ 增大的 $\mathrm{AR}(1)$ 漂移、偏置、尖峰与连续丢帧模拟器。

## 流程总览

```mermaid
flowchart TD
  V["第一视角鱼眼/RGB 视频与内参"] --> R["针孔校正"]
  R --> D["WiLoR 放宽检测 + SAM 3.1 补全"]
  R --> M["前景掩蔽 MegaSaM + MoGe-2"]
  D --> H["单裁剪手部网络（TwinBox 训练）"]
  H --> L["世界系提升与 Hampel 门控"]
  M --> L
  L --> C["CaliFlow 残差 Rectified Flow 精修与补空"]
  C --> O["MANO 登记、Whittaker 平滑与完整 3D 轨迹"]
```

## 源码运行时序图

**不适用**（截至 2026-12-28 官方仓库 `Yeezie6/MetHoR` 仅含 `README.md` 与 `assets/`，未发布训练或推理代码）。

## 实验与评测

- **相机系 RTE（mm，越低越好）**：5 个基准全第一；在未见 4 基准均值上 MetHoR **22.74 mm** vs EgoHand 34.68 mm；受控合成边缘移至 10% 可见度时，领先幅度由完整手的 17.7 mm 扩大到 63.6 mm；框约定由可见框切到全关节框时，腕距偏差变化至多 **4.0 个百分点**（既有方法最高 53.5 个百分点）。
- **世界系 W-MPJPE（mm，真值轨迹）**：未见 H2O 右手从 HaWoR **37.4** 降至 **15.7**（-58%）；OakInk2 从 42.9 降至 25.0；固定同一套轨迹/VO/平滑后手部网络自身仍贡献 13.2 mm（H2O）与 9.6 mm（OakInk2）净收益。
- **端到端 HOT3D**：SAM 3.1 补全将 FAcc 由 0.876 升至 **0.952**、MPJPE-p 由 16.70 降至 11.59 mm；CaliFlow 补空加精修将 1 s Action MPJPE 由 22.0 降至 **19.7 mm**。
- **速度与蒸馏**：单张 H20（batch 32）教师 19.87 ms/双臂帧，DINOv2 学生 Lite-L 9.85 ms（4 未见基准 RTE 仅差 0.1 mm）、Lite-B 4.39 ms。

## 与其他工作对比

- 相比 **HaWoR** 与 **EgoHand**：两者分别依赖对称框抖动或 2D 关键点横向纠偏，未能解耦截断框尺度与深度；MetHoR 直接用真实截断双裁剪共享完整 3D 目标。
- 相比 **MINT**（无框全图回归）：MINT 在截断 SHOW3D 手上仅检出 51%，MetHoR 结合 SAM 3.1 显著改善低可见度召回与腕部定位。
- 与 [Comet](paper-comet-egocentric-motion.md) 互补：MetHoR 专注出画手部度量重建，Comet 从头戴位姿+稀疏手+2D 关键点扩散生长全身运动。

## 工程实践

- **关键检查项**：处理鱼眼第一视角数据时，需显式统计校正后 FoV 内的出画关节比例；若下游策略训练使用 1 s 腕部轨迹，应对边界帧启用截断感知平滑与出画空窗标注。
- **依赖边界**：世界系恢复仍依赖离线 MegaSaM / MoGe-2 与已知针孔内参；无公开源码前无法直接复现训练。

## 局限与风险

- 世界系重建仍需离线视觉里程计、已知内参与针孔校正，短窗口尚未验证长时漂移与闭环回环（loop closure）。
- 手部刚入画时缺少历史运动线索，陌生手部尺寸在无物体接触线索时存在尺度歧义。
- 无 3D 真值的工厂实拍视频仅凭重投影贴合与时序平滑无法证明绝对深度精度。

## 结论

**一句话总判：第一视角手部监督的核心瓶颈之一是边缘截断引发的深度偏差，而非仅仅是手指姿态精度；TwinBox 双裁剪以零推理开销切断了「框大小→深度」捷径。**

1. **优先检查 FoV 与出画占比**：针孔校正可能把 80%+ 完整手帧压到 20%，不要直接拿全图可见手指标外推策略数据质量。
2. **区分 2D 重投影与 3D 腕深**：指尖贴合图像不代表腕深准确，应单独监控低可见度切片的 RTE。
3. **补空必须建模边界退化**：HaWoR 式干净边界掩码训练在真实出画前夕失效，应采用随截断度放大的相关噪声模拟器。
4. **关注 Lite-L 蒸馏路线**：DINOv2 学生在几乎不损精度的前提下将延迟减半。

## 关联页面

- [模仿学习](../methods/imitation-learning.md)
- [操作任务](../tasks/manipulation.md)
- [动作重定向](../concepts/motion-retargeting.md)
- [具身智能年末 39 项目技术地图](../overview/embodied-ai-year-end-39-projects-technology-map.md)

## 参考来源

- [MetHoR 论文全文归档（arXiv:2612.28413）](../../sources/papers/methor-arxiv-2612-28413.md)
- [MetHoR 官方项目页归档](../../sources/sites/methor.md)
- [MetHoR GitHub 仓核查](../../sources/repos/methor.md)
- [具身智能研究室年末 39 项目盘点](../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 推荐继续阅读

- [MetHoR arXiv 原文](https://arxiv.org/abs/2612.28413)
- [MetHoR 官方项目页](https://yeezie6.github.io/methor/)

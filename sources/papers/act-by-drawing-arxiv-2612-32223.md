# Act by Drawing: Robot Actions as Pixels for World Action Models

> 来源归档（paper / arXiv 全文核对）

- **标题：** Act by Drawing: Robot Actions as Pixels for World Action Models
- **类型：** paper
- **作者：** Runzhong Huang, Jiayi Su, Xiaoqian Cheng, Mi Yan, Shengliang Deng, Xiaoguang Zhao, Zhizheng Zhang, He Wang
- **arXiv：** [2612.32223](https://arxiv.org/abs/2612.32223)（v1，2026-12-19）
- **原文链接：** https://arxiv.org/html/2612.32223
- **代码状态：** 截至 2026-12-28 原文未列项目页或公开仓库
- **机构：** 北京大学（PKU）、银河通用（Galbot）、中国科学技术大学（USTC）、香港大学（HKU）、中国科学院自动化研究所（CASIA）、中关村人工智能研究院（ZGCA）
- **入库日期：** 2026-12-28
- **核对范围：** 已通读 arXiv HTML v1 全文（第 1–6 节：Abstract、Introduction、Related Work、3-band Action Panel 编解码与 Procrustes/软 L1/Sigmoid 拟合、残差门控、Wan2.2-5B 9 数据集 4,243 h 共训、LIBERO-Plus/Franka/Galbot 实验、范式与面板设计消融、FLUX 3 留出技能迁移、注意力机制分析及 Limitations）。
- **通读：** 已完成
- **二手线索：** [具身智能研究室年末 39 项目盘点](../blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 核心摘录

1. **纯视频控制（Action Panel）**：将本体状态（条件帧）与未来 6-DoF 末端位姿+夹爪开合（预测帧）直接渲染为画布内规范化的三带宽像素瓦片（对齐 DiT/VAE patch 网格），零新增动作头/非视觉损失，保持与视频预训练完全模态一致；① 姿态带：虚拟针孔射线经 $\mathbf{R}_k$ 旋转着 RGB，SVD/Huber 加权 Procrustes 闭式解码；② 位置带：R/G/B 三通道水平 1D 高斯峰，行中值 + 软 $L_1$ 拟合；③ 夹爪带：灰度 Sigmoid 阶跃。
2. **抗 VAE 压缩精度**：Wan2.2 VAE 往返误差跨 9 数据集仅 1.1–4.3 mm（位置）、0.6°–2.0°（旋转）、$\le0.002$（夹爪），自带拟合残差置信门控。
3. **主结果**：Wan2.2-5B 在 9 个异构数据集（4,243 h，单臂/双臂/手持统一表示）共训后：LIBERO-Plus（1,003 切片）**88.1%**（OpenWAM 81.7%、Cosmos Policy 86.1%、$\pi_{0.5}$ 85.6%）；全量 10,030 任务 88.3%；真机 Franka 6 任务均值 **75.8%**（OpenWAM 61.7%）；真机双臂 Galbot 3 任务均值 **58.3%**（OpenWAM 30.0%，递面包 100%）。
4. **留出技能迁移（FLUX 3）**：相同 DROID 数据下，panel-only 成功率约是原生 action token 的 2 倍（Full 101 vs 48/401，未见过 place-on-object 的 P-VNear 在 220 个留出任务上成功 51 vs 全量 T-Full 的 22）。
5. **局限**：条件帧绘实测状态而预测帧绘指令目标，接触/滞后下存在差异（仅记录实测状态如 Galbot 会混淆）；不编码力信号，扫地等长程接触任务仍低（$\le10\%$）；多为单随机种子。

## 对 wiki 的映射

- [Act by Drawing 论文实体页](../../wiki/entities/paper-act-by-drawing.md)
- [年末 39 项目技术地图](../../wiki/overview/embodied-ai-year-end-39-projects-technology-map.md)

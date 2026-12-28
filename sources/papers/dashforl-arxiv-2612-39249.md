# DashFORL: Stabilizing and Accelerating Contact-Rich First-Order Reinforcement Learning

> 来源归档（paper / arXiv 全文核对）

- **标题：** DashFORL: Stabilizing and Accelerating Contact-Rich First-Order Reinforcement Learning
- **类型：** paper
- **作者：** Derek Fan, Ben Gu, Thomas Chun Fai Lee, David Ologan, Aaron M. Johnson
- **arXiv：** [2612.39249](https://arxiv.org/abs/2612.39249)（v1，2026-12-23）
- **原文链接：** https://arxiv.org/html/2612.39249
- **代码状态：** 论文声明 `We will make the code publicly available upon acceptance`（截至 2026-12-28 无公开仓库）
- **机构：** 卡内基梅隆大学（CMU）
- **入库日期：** 2026-12-28
- **核对范围：** 已通读 arXiv HTML v1 全文（第 I–V 节：Abstract、Introduction、18 种几何配对碰撞梯度放大分析、接触求解迭代上限与 IFT 开销对比、DashFORL 六项仿真侧组件、BatchSHAC 算法 1、架构组件、G1 Joystick/LEAP Cube Rotate Z 初步结果及 Discussion and limitations）。
- **通读：** 已完成
- **二手线索：** [具身智能研究室年末 39 项目盘点](../blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 核心摘录

1. **碰撞梯度放大分析**：18 对几何体（1,024 次近对齐被动碰撞）中，全自动微分有 9 对 99.9% 分位放大超过 $10\times$；同时截断接触点与坐标系梯度（保留有符号距离梯度）后仅剩 4 对超 $10\times$，其中平行圆柱–圆柱从 $620{,}000\times$ 降至 $4{,}810\times$。
2. **求解收敛与 IFT**：Go1（1,024 环境，单步 RTX 5080）10 次迭代下隐式微分（IFT）固定增加 12–14 ms / 0.58 GB 显存，而展开反传从 1 次迭代的 20 ms / 1.5 GB 线性暴涨到 10 次迭代的 118 ms / 12.6 GB。
3. **DashFORL + BatchSHAC**：仿真侧（停点/框梯度、10 次求解+IFT、约束代价平滑、前向不变的反向接触预期、批中位相对梯度裁剪、SoftJAX 平滑奖励）+ 算法侧（`truncated batching` 切 $K$ 段并行反传、最大熵、重要性加权梯度复用）+ 架构侧（双分布式 critic、权重球面投影、倒残差块）。
4. **初步结果与局限**：G1 Joystick 上 BatchSHAC 约 10M 步/25 min 达回报 ~27，超过 PPO 200M 步/100 min 的 ~20；LEAP Cube Rotate Z 达 ~52 vs PPO ~47（10M vs 100M 步），原始 SHAC 均未学会。作者明确说明当前为初步结果，尚未完成 5-seed 全任务与逐项消融验证；~80% 时间仍在可微仿真（其中 2/3 在反向）。

## 对 wiki 的映射

- [DashFORL 论文实体页](../../wiki/entities/paper-dashforl.md)
- [年末 39 项目技术地图](../../wiki/overview/embodied-ai-year-end-39-projects-technology-map.md)

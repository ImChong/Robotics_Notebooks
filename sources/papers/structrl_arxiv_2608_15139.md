# StructRL: Structured Action-Space Exploration for Flow-Based VLAs（arXiv:2608.15139）

> 来源归档（ingest）

- **标题：** StructRL: Structured Action-Space Exploration for Flow-Based VLAs
- **短名：** StructRL
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2608.15139>
- **PDF：** <https://arxiv.org/pdf/2608.15139>
- **项目页：** <https://flyfaerss.github.io/structrl/>
- **入库日期：** 2026-08-23
- **索引来源：** [具身智能小站 9 篇盘点](../blogs/wechat_embodied_station_9_papers_open_source_2026-08-23.md)（<https://mp.weixin.qq.com/s/CXOf3PU8-H6OzI77vnhZMA>）
- **一句话说明：** 动作空间结构化探索缓解 flow-VLA 在线 RL 的 Structured Noise Dilution。

## 开源状态（步骤 2.5，2026-08-23）

- **待发布**：项目页无公开代码链。

## 核心摘录（面向 wiki 编译）

### 摘录 1：方法要点

- 确定性 ODE decoder + 动作空间 AR(1) 噪声 + last-step replay；LIBERO/ManiSkill/真机验证。

**对 wiki 的映射：** vla、online-rl、flow-matching

### 摘录 2：结果（公众号归纳）

- 动作空间结构化探索缓解 flow-VLA 在线 RL 的 Structured Noise Dilution。

## 对 wiki 的映射

- 升格 [`wiki/entities/paper-structrl.md`](../../wiki/entities/paper-structrl.md)

## 当前提炼状态

- [x] 方法要点与开源核查
- [x] wiki 实体回链

## 一手全文核对

- **固定原文：** <https://arxiv.org/pdf/2608.15139v1>
- **核对范围：** §3–6、图 4、附录 E 真机协议、动作扰动注入位置和 last-step replay。
- **通读：** 已完成

FR3 拿香蕉任务相同 10 条示范，60 分钟后结构化探索 21/25 对高斯噪声 14/25；插充电头另设不同动作维数与块长度。仿真消融中注入位置主要改善 OOD，结构化主要改善学习效率。

工程边界：保持 flow 解码确定性，把时间相关与分组噪声加在已生成动作块；保存最后一步以对应动作空间似然更新。对照必须固定示范、交互预算和人介入规则。

[对应节点](../../wiki/entities/paper-structrl.md)。

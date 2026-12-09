---
type: entity
tags: [motion-retargeting, humanoid, mocap, hmi-opensource-table, project]
status: complete
updated: 2026-12-09
summary: "DDR：跳过先做运动学重定向再补动力学的两阶段流程，直接在物理仿真中用采样式MPC与CEM搜索目标本体动作，使视频模仿参考同时满足任务空间与动力学约束；源码尚未发布。"
related:
  - ../concepts/motion-retargeting.md
  - ../methods/motion-retargeting-gmr.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/hmi-opensource-projects-coverage.md
sources:
  - ../../sources/papers/ddr-direct-dynamics-retargeting.md
  - ../../sources/repos/humanoid-motion-intelligence.md
  - ../../sources/papers/ddr-direct-dynamics-retargeting_arxiv_2605_23762.md
  - ../../sources/sites/ddr-direct-dynamics-retargeting-project.md
arxiv: "2605.23762"
original:
  - ../../sources/papers/ddr-direct-dynamics-retargeting_arxiv_2605_23762.md
---

# DDR

[DDR](https://arxiv.org/abs/2605.23762) 收录于具身智能研究室 [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md) 的「动作数据与重定向」分组，是本库为该入口建立的独立详情节点。

## 一句话定义

跳过先做运动学重定向再补动力学的两阶段流程，直接在物理仿真中用采样式MPC与CEM搜索目标本体动作，使视频模仿参考同时满足任务空间与动力学约束；源码尚未发布。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DDR | Direct Dynamic Retargeting | 在物理仿真中直接跟踪人体关键点 |
| MoCap | Motion Capture | 人体动作采集，常作重定向上游 |
| IK | Inverse Kinematics | 由任务空间目标求关节角 |
| SMPL | Skinned Multi-Person Linear Model | 参数化人体网格与姿态 |

## 为什么重要

几何参考在求解时只提供热启动。优化直接追踪人体关键点，使机器人接触和保持平衡时可以偏离几何解。论文用相同 CEM-MPC 求解器隔离了跟踪空间和中间参考两种因素。

## 核心原理

### 在技术路线中的位置

| 字段 | 内容 |
|------|------|
| 主表分组 | 动作数据与重定向 |
| 官方入口 | https://arxiv.org/abs/2605.23762 |
| 开源状态（据主表） | 待发布 / 未开源或仅有项目页 |

主表给出的技术定位可压缩为：

> 跳过先做运动学重定向再补动力学的两阶段流程，直接在物理仿真中用采样式MPC与CEM搜索目标本体动作，使视频模仿参考同时满足任务空间与动力学约束；源码尚未发布。

阅读时建议抓住三点：**(1) 输入是什么数据或观测；(2) 输出是参考轨迹、策略、数据还是中间件能力；(3) 公开材料能否支撑训练/部署复现。**

### 流程直觉（对照主表叙事）

```mermaid
flowchart LR
  A["上游数据 / 观测 / 配置"] --> B["DDR"]
  B --> C["下游策略 / 部署 / 评测"]
```

具体模块边界以官方文档为准；本页不替代 README。

## 原文核对

同一 MuJoCo CEM-MPC 求解器、预算和几何热启动下，DDR 仅在任务空间跟踪人类关键点。在 ACCAD 上，骨盆偏差小于 10 cm 的比例由 IDR-J 的 31.1% 升至 55.8%。H1-2 实机定量步行接触统计仅一轮，且整个实验限于平地。

[论文 PDF](https://arxiv.org/pdf/2605.23762v2) · [原文归档](../../sources/papers/ddr-direct-dynamics-retargeting_arxiv_2605_23762.md)

## 源码运行时序图

**待核对**。论文说明将公开源码与平地 AMASS 参考轨迹。作者页面运行配置中的 Code 和 Dataset 地址都是空字符串，未定位可下载的实现。

> 核对依据（2026-12-09）：<https://gepetto.github.io/robot-motion/ddr/>、<https://gepetto.github.io/robot-motion/ddr/static/js/links.js>。

## 工程实践

将离线参考轨迹求解和真机闭环策略分开评估，对照时固定优化预算、热启动和运动片段。

1. **先核入口类型**：若是 GitHub/Gitee 仓库，从 README 的安装、训练与部署章节入手；若是项目页/论文，先确认是否已挂代码或权重。
2. **对齐本体与接口**：人形项目需核对关节顺序、控制频率、观测契约与仿真后端（Isaac / MuJoCo 等）是否与本机栈一致。
3. **按主表定位做消融**：主表强调的可分拆实验切口（例如只换重定向约束、只换部署层）应优先验证，避免一上来全链路重训。
4. **记录开源边界**：若仅有权重、Sim2Sim 或说明文档，不要假设训练管线可复现。

| 检查项 | 建议 |
|--------|------|
| 许可与星标时效 | 以官方仓库页面为准 |
| 支持机器人 / 仿真 | 读 assets 与 task 配置 |
| 真机入口 | 查找 SDK、ROS、ONNX/JIT 导出说明 |

## 局限与风险

- **主表是策展摘要**：细节、指标与许可以一手来源为准；本页只做知识库节点与导航。
- **开源状态可能变化**：标为待发布的项目后续可能放码；已开源仓库也可能拆分或迁移路径。
- **不要与同名论文页混淆**：若本库另有 `paper-*` 深读页，以论文页承载方法细节，本实体页侧重工程入口与选型。

## 关联页面

- [动作重定向纵深路线](../../roadmap/depth-motion-retargeting.md) · 对应 Stage 3。
- [Model Predictive Control (MPC，模型预测控制)](../methods/model-predictive-control.md) — 采样式 MPC 与 CEM 在物理仿真中搜索动作，区别于仅拟合骨架的运动学步骤。

- [motion-retargeting](../concepts/motion-retargeting.md)
- [motion-retargeting-gmr](../methods/motion-retargeting-gmr.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [开源主表覆盖索引](../queries/hmi-opensource-projects-coverage.md)

## 参考来源

- [原文归档](../../sources/papers/ddr-direct-dynamics-retargeting_arxiv_2605_23762.md)
- [官方项目页核对](../../sources/sites/ddr-direct-dynamics-retargeting-project.md)
- [DDR 来源归档](../../sources/papers/ddr-direct-dynamics-retargeting.md)
- [Humanoid Motion Intelligence 仓库归档](../../sources/repos/humanoid-motion-intelligence.md)
- [开源项目主表（上游）](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)

## 推荐继续阅读

- [官方入口](https://arxiv.org/abs/2605.23762)
- [Humanoid Motion Intelligence 知识库实体页](./humanoid-motion-intelligence.md)

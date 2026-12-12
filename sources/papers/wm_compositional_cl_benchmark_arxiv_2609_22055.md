# Compositional CL WM Benchmark（arXiv:2609.22055）

> 来源归档（paper）

- **标题：** Benchmarking World Models for Continual Learning on Compositional Tasks
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.22055>
- **PDF：** <https://arxiv.org/pdf/2609.22055>
- **项目页：** https://object814.github.io/Compositional-Continual-Learning/
- **入库日期：** 2026-09-21
- **一句话说明：** 把 world model 持续学习拆成 action/perception 组合轴，用重组已见 primitives 的任务序列单独测 reuse 与 forgetting；模块化 PWM 更平衡但仍未完全解决。

## 开源状态

- **待发布**（步骤 2.5 核查，2026-09-21）
- 项目页/arXiv 截至入库日的可运行代码链接核查结论见上。

## 核心摘录

1. **策展档位：** 扫读（[具身小站 10 篇盘点](../blogs/wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md)）
2. **机构：** 牛津大学
3. **导读要点：** 现有 CL benchmark 常把复用与快速学习新交互混在一起；该工作用组合任务末端隔离知识复用。

## 对 wiki 的映射

- [paper-wm-compositional-cl-benchmark](../../wiki/entities/paper-wm-compositional-cl-benchmark.md)
- [10 篇技术地图](../../wiki/overview/contact-rich-sim-10-papers-technology-map.md)

## 固定原文复核 · 2026-12-12

- **原文：** <https://arxiv.org/html/2609.22055v1>
- **核对范围：** HTML v1 全文，六组课程、图 4–5 路由与消融及结论。
- **通读：** 已完成

- **结果边界：** 模块化动力学接近零遗忘而保留前向迁移，只在使用依赖示范的诊断编码器时得到支持；撤掉该条件后与单体基线相近。
- **复核注意：** 只在模拟在线 MBRL、单一配置预算下测试；固定路由难覆盖需要按执行阶段换原语的任务。

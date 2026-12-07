# WorldGym

> 来源归档（ingest · 深蓝世界模型 15 项目 第 15/15）

- **通读：** 已完成
- **核对版本：** [作者原文 PDF](https://arxiv.org/pdf/2506.00613v3)（含本版本补充材料与附录，如有）。

- **标题：** WorldGym
- **类型：** paper
- **路线分类：** 03 虚拟沙盒（[微信公众号编译](../blogs/wechat_shenlan_world_models_15_open_source_2026.md)）
- **出处：** —
- **论文链接：** <https://arxiv.org/abs/2506.00613>
- **文内引用（2026-06-02）：** 13
- **索引来源：** [wechat_shenlan_world_models_15_open_source_2026.md](../blogs/wechat_shenlan_world_models_15_open_source_2026.md)（<https://mp.weixin.qq.com/s/KZT8sI4n7GvHWyM20wN3gg>）
- **入库日期：** 2026-06-03
- **一句话说明：** WM 作策略评估虚拟靶场；VLM 奖励 + MC 模拟，与真机排名高度相关。

## 核心摘录（策展，非全文）

- **在 15 项目地图中的位置：** 03 虚拟沙盒，编号 **15/15**。
- **公众号导读要点：** WM 作策略评估虚拟靶场；VLM 奖励 + MC 模拟，与真机排名高度相关。

## 对 wiki 的映射

- Wiki：[`wiki/entities/paper-shenlan-wm-15-worldgym.md`](../../wiki/entities/paper-shenlan-wm-15-worldgym.md)
- [world-models-15-open-source-technology-map](../../wiki/overview/world-models-15-open-source-technology-map.md)
- [world-models-route-03-virtual-sandbox](../../wiki/overview/world-models-route-03-virtual-sandbox.md)

## 参考来源（原始）

- 论文：<https://arxiv.org/abs/2506.00613>
- 微信公众号编译：[wechat_shenlan_world_models_15_open_source_2026.md](../blogs/wechat_shenlan_world_models_15_open_source_2026.md)

## 原文通读补记（2026-12-07）

- §2–3：动作条件自回归视频模型作为环境，被测策略读生成帧并回送动作，VLM 读取轨迹和语言指令给成功判定；附录 A/B 分别给视频模型及 VLM 提示与误差分析。
- §4 图 4a：对论文测试范围内的真机任务与模型评估，Pearson r=0.78；不是两者成功率相同，也不支持给任意策略排序。附录 C–E 分列视频预测／扩散策略及 Bridge、Google Robot、OOD 初始图和干扰物实验。
- 附录 F 表 9：A100 上生成 40 帧，预测跨度从 1 帧改为 4 帧，耗时 93 秒降至 33 秒；这只是指定生成工作负载。公开 Web 演示不是复现整套策略评测的证据，视频与裁判均可能产生误判。

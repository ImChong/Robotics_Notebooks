# PhysBrain 1.5: From Vision-Language Models to Physical Foundation Models

> 来源归档（ingest）

- **标题：** PhysBrain 1.5: From Vision-Language Models to Physical Foundation Models
- **简称：** PhysBrain 1.5
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.14973>
- **PDF：** <https://arxiv.org/pdf/2609.14973>
- **代码：** <https://github.com/DeepCybo-PhysAI/PhysBrainEvalKit>

- **入库日期：** 2026-09-15
- **索引来源：** [具身智能小站 9+EffVLA 盘点](../blogs/wechat_embodied_station_9_papers_resources_effvla_2026-09-15.md)
- **一句话说明：** 统一 token 具身理解 / ActionPiece / 未来态预测；28 benchmark Overall 72.5 开源 SOTA（**复用既有实体**）。

## 开源状态（步骤 2.5，2026-09-15）

**结论：已开源**

## 核心摘录

### 摘录 1

统一 token 具身理解 / ActionPiece / 未来态预测；28 benchmark Overall 72.5 开源 SOTA（**复用既有实体**）。

**对 wiki 的映射：** [paper-sa-2512-16793-physbrain-human-egocentric-data-as-a-bridge-from](../../wiki/entities/paper-sa-2512-16793-physbrain-human-egocentric-data-as-a-bridge-from.md)（**复用既有实体，不新建**）

## 当前提炼状态

- [x] 项目页/仓库核查
- [x] wiki 映射

## 本轮一手核对

- **通读：** 已完成
- 核对 [arXiv v1 全文 PDF](https://arxiv.org/pdf/2609.14973v1)，37 页，§1–6、图 1–6、表 1–7、附录 A/B（具身与通用评测、可视化）；2026-09-14，DeepCybo Team。
- 这是独立的 1.5 技术报告，不是历史策展 ID 2512.16793。表 4 的 72.5 是 28 项理解榜均值，14 项开放模型最佳，24 项前二；§5.3 提供离线动作预测与未来态可视化，不报告机器人闭环成功率。
- §2 的共享输出词表包含各自的 action 和 visual 子集，未来三模态使用冻结的 VQ 解码器；表 1 还含通用多模态训练数据，不要把“具身预训练监督全部来自人类视频”扩张为全部预训练数据。

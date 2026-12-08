# GR-1: Video Generative Pre-training for Manipulation

> 来源归档（ingest · 深蓝世界模型 15 项目 第 09/15）

- **标题：** GR-1: Video Generative Pre-training for Manipulation
- **类型：** paper
- **路线分类：** 02 联合架构（[微信公众号编译](../blogs/wechat_shenlan_world_models_15_open_source_2026.md)）
- **出处：** ICLR 2024
- **论文链接：** <https://arxiv.org/abs/2312.13139>
- **文内引用（2026-06-02）：** 358
- **索引来源：** [wechat_shenlan_world_models_15_open_source_2026.md](../blogs/wechat_shenlan_world_models_15_open_source_2026.md)（<https://mp.weixin.qq.com/s/KZT8sI4n7GvHWyM20wN3gg>）
- **入库日期：** 2026-06-03
- **一句话说明：** GPT 风格端到端预测动作+未来图像；大规模视频预训练后机器人微调。
- **核对范围：** 2026-12-07，通读 arXiv:2312.13139v2 正文 §1–5、附录 A.1–A.6，含 CALVIN 分拆、真机协议及 Tables 1–7。
- **通读：** 已完成

## 核心摘录（策展，非全文）

- **在 15 项目地图中的位置：** 02 联合架构，编号 **09/15**。
- **公众号导读要点：** GPT 风格端到端预测动作+未来图像；大规模视频预训练后机器人微调。

## 对 wiki 的映射

- Wiki：[`wiki/entities/paper-shenlan-wm-09-gr1.md`](../../wiki/entities/paper-shenlan-wm-09-gr1.md)
- [world-models-15-open-source-technology-map](../../wiki/overview/world-models-15-open-source-technology-map.md)
- [world-models-route-02-joint](../../wiki/overview/world-models-route-02-joint.md)

## 参考来源（原始）

- 论文：<https://arxiv.org/abs/2312.13139>
- 微信公众号编译：[wechat_shenlan_world_models_15_open_source_2026.md](../blogs/wechat_shenlan_world_models_15_open_source_2026.md)

## 本批核对

- **机制**　冻结 CLIP 和 MAE 视觉编码器。Ego4D 视频前训练使用 OBS 译码未来图像，机器人微调加入 ACT 动作头，并保留视频损失。附录按 1,000 条 CALVIN 链评测，每步最多 360 个时间步。
- **评测**　CALVIN 的连续任务平均完成数在 ABCD→D 为 4.21，在未见场景 ABC→D 为 3.06。保留未来预测但取消视频预训练时，ABCD→D 降至 3.82。真机在未见物体类别上的成功率是 30%，明显低于未见实例的 73%。
- **适用范围**　未来帧预测有遮挡细节丢失。仿真中更远预测并未持续增益，无预训练的消融以 3 步优于 1 步和 5 步。

- [论文页面](https://arxiv.org/abs/2312.13139v2)
- [论文 PDF](https://arxiv.org/pdf/2312.13139v2)

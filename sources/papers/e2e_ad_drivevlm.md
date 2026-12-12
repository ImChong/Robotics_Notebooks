# DriveVLM: DriveVLM: The Convergence of Autonomous Driving and Large Vision-Language Models（arXiv:2402.12289）

- **核对范围：** [arXiv:2402.12289v5 全文](https://arxiv.org/pdf/2402.12289v5)（PDF 30 页）；§§1–7 与附录 A–C，重点核对表 2、表 6–9、车载双处理器配置和评估协议。
- **通读：** 已完成

**复核要点：** §6 的两颗 OrinX 分别运行高频端到端驾驶系统与低频 DriveVLM，作者报告后者平均推理 410 ms；这是指定部署的模型推理而非端到端制动时间，不能用离线碰撞指标或车载展示替代道路安全验收。


> 来源归档（ingest）

- **标题：** DriveVLM: The Convergence of Autonomous Driving and Large Vision-Language Models
- **缩写：** **DriveVLM**
- **类型：** paper / end-to-end autonomous driving
- **arXiv：** <https://arxiv.org/abs/2402.12289>
- **Venue：** CoRL 2025
- **机构：** 清华大学 MARS Lab（Tsinghua）；理想汽车（Li Auto）
- **项目页：** https://tsinghua-mars-lab.github.io/DriveVLM/
- **代码：** 无（见开源状态）
- **入库日期：** 2026-07-24
- **策展来源：** [深蓝AI 端到端十大盘点](../../sources/blogs/wechat_shenlan_ai_ad_e2e_top10.md)
- **一句话说明：** 用 VLM 做场景描述→分析→层次化规划的类人 Chain-of-Thought，并以 Dual 架构把低频深度思考与高频控制结合。

## 开源状态（2026-07-24）

- **部分开放（项目页）** — 代码：无（见开源状态）；项目页：https://tsinghua-mars-lab.github.io/DriveVLM/

## 核心摘录

- **演进线索：** VLM 链式思考
- **机制要点：** 见 wiki 实体页「核心原理」
- **指标索引：** 以论文 / 项目页表格为准；盘点强调长尾场景理解与 Dual 实时性权衡。

## 对 wiki 的映射

- 主实体：[paper-drivevlm](../../wiki/entities/paper-drivevlm.md)
- 父节点：[e2e-autonomous-driving-top10-algorithms](../../wiki/overview/e2e-autonomous-driving-top10-algorithms.md)
- 策展博客：[wechat_shenlan_ai_ad_e2e_top10](../../sources/blogs/wechat_shenlan_ai_ad_e2e_top10.md)

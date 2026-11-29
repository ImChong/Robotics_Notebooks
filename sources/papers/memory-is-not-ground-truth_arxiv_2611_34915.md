# Memory Is Not Ground Truth: Revising Navigation Authority under Unreliable VLM Evidence for Persistent Semantic Navigation

- **作者：** Sumukh Shrote、Shenbagaraj Kannapiran、Eric Eaton、Camillo Jose Taylor
- **机构：** 宾夕法尼亚大学 GRASP 实验室
- **版本：** arXiv:2611.34915v1，2026-11-25，预印本
- **原文：** [摘要](https://arxiv.org/abs/2611.34915) · [HTML](https://arxiv.org/html/2611.34915v1) · [PDF](https://arxiv.org/pdf/2611.34915v1)
- **核对范围：** v1 全文 §I–VII、图 1–3 和表 I–V，重点区分可见性实验、成对移除实验、记忆动作权限状态与高层导航决策。未运行实机。
- **通读：** 已完成

- §III–IV：只更新历史图像是否有权作为导航目标，非推断物体实际存在性。当前图像严格验证失败后先按 CLIP/FAISS 检索；历史图像验证正例只支持返回旧观察位姿，完成任务须有新正例。
- E1：256 图像中人眼能见目标 63 张，严格验证命中 42 张、漏 21 张。置信度阈值属于决策接口，不是校准过的概率。
- E2、E3：相邻 40 对近位姿复查中 36 对结果相同；蓝椅三个锚点在保留与移走条件各产生完全相同的六连漏检。按几何区分观察或提示词改写不保证消除歧义。
- E4：共享同一条陈旧历史的 3 个配对决策上下文中，基线 3/3 选旧位姿，本文 3/3 发布语义前沿。补充运动试验用同一 VLM 处理 17 个观察、发起 9 次严格核验并生成新正例；不是单独验证休眠记忆复活。长距离物理移动由人执行，不是端到端自主成功率。
- **开放状态：** 截至 2026-11-29，未确认本文专用作者项目、运行代码或日志数据下载入口；论文引用的通用模型与检索库不能替代本文实现。

- **Wiki：** [记忆不是环境真值](../../wiki/entities/paper-memory-is-not-ground-truth.md)

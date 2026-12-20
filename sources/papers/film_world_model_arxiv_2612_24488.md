# Film World Model：论文核读 / Film World Model Reading Notes

- **原文：** [arXiv:2612.24488v1](https://arxiv.org/abs/2612.24488v1) · [PDF](https://arxiv.org/pdf/2612.24488v1) · [HTML](https://arxiv.org/html/2612.24488v1)
- **作者：** Jialong Zuo、Haotong Zuo、Yongtai Deng、Akide Liu、Ziyun Dai、Chen Li、Yujie Wei、Quanhao Li、Yuchen Zhong、Jiyuan Xia、Nong Sang、Chenwei Xie、Chaojie Mao、Xiang Wang、Shiwei Zhang、Changxin Gao。
- **版本：** 2026-12-15 提交的 v1，arXiv 预印本；与对比方法 FilmWorld 不是同一工作。
- **核对范围：** 45 页 PDF 的 §1–6、表图和附录 A–E；含状态及调度算法、对照配置、20 场景清单与 S01 完整题例、评分协议、逐场景与逐小说结果、跨场景时钟、代理粒度单例、人评及失败案例。
- **通读：** 已完成
- **未获得的独立材料：** 附录 B.2 提及另有全量 20 剧本、400 题、答案和评测提示的补充包；PDF 内只有场景清单、完整 S01 题例及核心提示。核对了 arXiv TeX 源包中的事件及事实 JSON 示例；源包无全量补充数据，亦未确认独立下载，不能将读完 PDF 等同于审阅全部原始评测材料。

| 原文位置 | 核对笔记 |
|---|---|
| §3、附录 A | 图的事实有效期与编译后的场景时间不同；观察窗口可以跳过动作但不会撤销其效果。附录 A.4 给出 Seedance 默认后端和特定请求的 Wan 备用后端；对照按同一规则运行。 |
| §4、附录 B | 4 个焦点类别各 5 场景。每场 10 道焦点题、5 道叙事题、5 道一致性题，四个焦点维各 50 题，两个全局维各 100 题；不是 400 题写成同权平均。 |
| §5、附录 C | 固定视频的评分波动与重新生成的波动不同。附录跨场景案例包含 19 个动作、14 个镜头、5 组、94.5 秒代理；回家段把 29.5 秒执行剪成 16.5 秒，但保留未入镜动作的后果。 |
| 附录 D–E | 人评与自动分数在方法级比较，实体一致性相关最高；叙事、状态和镜头观测的排序一致性较低。变更某条故事事实可能使下游状态及镜头失效。 |

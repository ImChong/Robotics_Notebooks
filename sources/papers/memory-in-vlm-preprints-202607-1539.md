# Memory in Vision-Language Models: Taxonomy, Mechanisms, and Applications

- **类型：** paper（综述）
- **作者：** Shao-Jun Xia、Yizhuo He、Yuner Zhang、Yifan Jiang、Xiaoyang Chen、Liangxi Liu、Chenwen Luo、Jinbao Wang
- **机构：** 杜克大学、谷歌、卡内基梅隆大学、宾夕法尼亚大学、南加州大学、北卡罗来纳大学教堂山分校、美国东北大学、深圳大学
- **版本：** Preprints.org 202607.1539 v3，2026-09-21 发布，未经同行评审。
- **DOI：** [10.20944/preprints202607.1539.v3](https://doi.org/10.20944/preprints202607.1539.v3)
- **原文：** [HTML v3](https://www.preprints.org/manuscript/202607.1539/v3) · [官方 PDF](https://www.preprints.org/frontend/manuscript/135b1f7b7f50dfcc23c9ddaa84979326/download_pub)
- **配套资源：** [作者仓库](https://github.com/Xzcv-hub/Awesome-Memory-in-VLM) · [仓库归档](../repos/awesome-memory-in-vlm.md)
- **核对范围：** 2026-12-02 核对 v3 HTML 正文第 1–8 节及官方 PDF（60 页，含封面与参考文献），对照图 1、5–8、表 1–3。
- **通读：** 已完成
- **许可：** 预印本 CC BY 4.0；独立引用的资源遵循各自许可。
- **一句话说明：** 把 VLM 记忆按时间范围、存储位置、内容和操作拆开描述，再以应用、评测和运维约束说明这些选择如何联动。

## 核心摘录与映射

1. §2–3、图 1、5–6：时间范围不是存储位置，表示形式也不是操作本身；短时、回合内和跨会话的生命周期可与多种内外部存储组合。对 wiki 的映射：[四轴与生命周期](../../wiki/entities/paper-memory-in-vision-language-models.md#核心原理)。
2. §4、表 2–3：基准覆盖八类应用，指标同时包含证据检索／接地、任务成绩、时间、保持、执行及系统开销等，不能直接混排。对 wiki 的映射：[评测证据](../../wiki/entities/paper-memory-in-vision-language-models.md#评测与证据)。
3. §5.4、§6–8：导航、操作、驾驶及三维空间记忆对状态和过时证据的处理不同；系统应校验原始证据、记忆更新及遗忘。对 wiki 的映射：[工程实践](../../wiki/entities/paper-memory-in-vision-language-models.md#工程实践)。

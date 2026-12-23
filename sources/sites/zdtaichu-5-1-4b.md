# ZDTaichu5.1-4B 官方技术文章

- **类型：** site / technical blog
- **发布方：** ZDTaichu Team
- **链接：** <https://taichu-ai.github.io/ZDTaichu5.1-4B/>
- **完整图表：** <https://taichu-ai.github.io/ZDTaichu5.1-4B/data/benchmarks.js>
- **代码：** <https://github.com/Taichu-AI/ZDTaichu5.1-4B>；[仓库归档](../repos/zdtaichu-5-1-4b.md)
- **模型：** [HF](https://huggingface.co/TaichuAI/ZDTaichu5.1-4B)；[ModelScope](https://modelscope.cn/models/TaichuAI/ZDTaichu5.1-4B)
- **数据：** [RUA-SFT 归档](../datasets/zdtaichu-5-1-rua-sft.md)、[RUA-RL 归档](../datasets/zdtaichu-5-1-rua-rl.md)
- **复核快照：** 2026-12-23。HTML SHA-256 为 `2ab3ee5f80493e1da3ed944e84f1d3768e705797aeb17818c8dcc7f9267d4b26`，图表 JS SHA-256 为 `d29b5041b0c7b07e3bbcad20831f0f3584c7e157a45a72916fd5c9725b1becd2`。
- **核对范围：** 官网 HTML 全文六节、图表 JS 中 With VLA/Direct EEF/专项版及 14 项和 5 项视觉表、三项真机展示文字与链接、架构及训练技术、引用与发布资产；未逐帧核对视频，非运行复现。官方引用为博客而非论文。
- **通读：** 已完成
- **入库日期：** 2026-12-22

高层模型读多视角观测、输出 Python，交执行器反馈；85.00%、64.00%、46.80% 对应 With VLA 仿真，Direct EEF 不同；RoboDojo 38.77 / 34.17% 是未公布权重的专用版。无重复真机试验分母。见 [模型节点](../../wiki/entities/zdtaichu-5-1-4b.md)。

RoboDojo 的 Direct EEF 表与专项表给出了不同的 Astra 和 Fast RUA-27B 基线。图表未附逐回合记录，也未将所有汇总行绑定到单一发布清单。项目页列三项真机视频及回放，真机脚本列为待发布。

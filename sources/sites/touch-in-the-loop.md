# Touch in the Loop 官方项目主页

- **类型：** site
- **链接：** https://bl9cksheep.github.io/touch-in-the-loop/
- **论文：** [2612.13532v1](../papers/touch-in-the-loop.md)
- **代码：** https://github.com/bl9cksheep/touch-in-the-loop-code
- **数据集：** https://huggingface.co/datasets/bl9cksheep/TouchAtlas
- **模型卡：** https://huggingface.co/bl9cksheep/TouchCompass
- **核对范围：** 2026-12-30，主页全部公开文本和表格、项目链接、官方代码 README 与 HF 公开 API 文件清单；未下载视频或 gated 数据和模型卡正文。

项目主页报告八项真机任务平均评分 73.75，TouchAtlas 预训练后 79.75（不是成功率）。公开源码更新为部分开源：网络架构与采集工具可用；训练、完整推理与检查点仍待发布。

- [TouchAtlas API](https://huggingface.co/api/datasets/bl9cksheep/TouchAtlas)：revision 04f9fd3ba469547c71fcd0f4187f416ebe526554，2026-12-21 更新，auto gated，CC BY-NC-4.0。文件列表 1,806 项，其中 1,803 个 tar.zst，assembly 696、operating 465、handling 379、processing 263；其他三项为 README、.gitattributes、download_link.txt。匿名 raw README 返回 401，未申请访问或验证 archive 内容；不能断言当前样本覆盖全部 32,081 条。
- [TouchCompass API](https://huggingface.co/api/models/bl9cksheep/TouchCompass)：revision d27bba2dd09e89cc7572db80220077a82322453b、manual gated、仅 2 个文件（README、.gitattributes）；usedStorage 0，未见权重，匿名 raw README 返回 401。数据与模型访问和许可分别核对。

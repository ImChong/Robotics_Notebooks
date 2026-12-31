# OpenDCAI/Coding2Anything 官方综述配套资源

- **仓库：** [OpenDCAI/Coding2Anything](https://github.com/OpenDCAI/Coding2Anything)
- **固定核对版本：** [591eab0780135fa56950988512ee41a6b1b173dd](https://github.com/OpenDCAI/Coding2Anything/tree/591eab0780135fa56950988512ee41a6b1b173dd)
- **论文：** [arXiv:2612.11844v3](https://arxiv.org/abs/2612.11844v3)，[全文归档](../papers/coding2anything_arxiv_2612_11844.md)
- **公开状态：** 综述配套资料公开；固定版本未见 LICENSE，授权范围需确认。未提供统一的模型、机器人训练/推理/真机控制器。
- **核对日期：** 2026-12-31

## 资料结构和版本关系

- README 英文/中文、CITATION.cff、scope.md、evidence-policy.md、LITERATURE_UPDATES.md、CONTRIBUTING.md 说明收录边界和证据政策。README 仍以 v2（12-10）为最新版本，正文采用更新的 v3（12-22）。
- `papers.json` 实际解析 71 个唯一 ID；七域数量为 10、9、11、10、11、11、9；47 方法、21 基准、2 工具、1 数据集；71 条均为 abstract_checked，不能把作者核对摘要标成逐篇全文核对。
- `domains.json` 7 个域；`manuscript-references-2026-12-03.json` 历史快照 177 条，区别于 v3 的 256 条参考文献和 129 个基准登记。
- `catalog-evidence.md` 提供证据记录，资源类型、core/context、核对深度互相独立。后续文献更新为单独条目。
- `reference-explorer.html` 是可离线打开的静态浏览器，不依赖机器人或模型：内嵌三个 JSON 块，normalize 整理两种视图，render 过滤、排序、分页，exportCsv 转义并生成下载文件；链接限制为 HTTPS。作者另提供 ZIP 打包配套资料。这里只核查文件与网页代码，不宣称运行机器人。

## 官方入口

- [参考目录](https://github.com/OpenDCAI/Coding2Anything/blob/591eab0780135fa56950988512ee41a6b1b173dd/catalog-evidence.md)
- [证据政策](https://github.com/OpenDCAI/Coding2Anything/blob/591eab0780135fa56950988512ee41a6b1b173dd/evidence-policy.md)
- [离线参考浏览器](https://raw.githubusercontent.com/OpenDCAI/Coding2Anything/591eab0780135fa56950988512ee41a6b1b173dd/reference-explorer.html)

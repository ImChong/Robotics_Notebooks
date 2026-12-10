# epic-kitchens/epic-kitchens-download-scripts

- **URL：** <https://github.com/epic-kitchens/epic-kitchens-download-scripts>
- **关联标注仓：** <https://github.com/epic-kitchens/epic-kitchens-100-annotations>
- **通读：** 已完成
- **核对范围：** 通读 `epic-kitchens/epic-kitchens-download-scripts@4f11fb2b` 的 `README.md` 与 `epic_downloader.py`（`EpicDownloader` 解析 split CSV、MD5 表与勘误表，从布里斯托大学数据镜像按分割与模态下载视频、光流与手部掩码并校验哈希）。

## 运行入口核对

- **提交及入口：** [`epic-kitchens/epic-kitchens-download-scripts@4f11fb2b`](https://github.com/epic-kitchens/epic-kitchens-download-scripts/tree/4f11fb2b579833f360c3c7bb917bf1e24a9787b5) · [`epic_downloader.py`](https://github.com/epic-kitchens/epic-kitchens-download-scripts/blob/4f11fb2b579833f360c3c7bb917bf1e24a9787b5/epic_downloader.py)
- **核对结果：** `epic_downloader.py` 构造 `EpicDownloader`，读取 `data/epic_55_splits.csv`、`epic_100_splits.csv`、`md5.csv` 与 `errata.csv`，按 `--rgb-frames` / `--flow-frames` / `--videos` 等参数拉取数据并执行 MD5 校验。
- **对应条目：** [EPIC-KITCHENS](../../wiki/entities/paper-aff-1804-02748-scaling-egocentric-vision-the-epic-kitchens-dataset.md)

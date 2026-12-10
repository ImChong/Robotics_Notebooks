# WebDataset: Sharded Training Data · TAR 分片与流式训练数据 一手资料档案

- **类型：** 官方技术文档与源码
- **入库日期：** 2026-12-10
- **通读：** 已完成
- **核对范围：** 官方 README、格式与 Python 管线文档、许可证、compat.py、tariterators.py 和 writer.py 的样本/分片路径。固定提交 e0953f9bba17b416d5792d5a263b171c266e78be；BSD-3-Clause，包版本字段 1.0.2 不等于指定 PyPI 发布包。
- **验证边界：** 技术文档与关键源码审阅；没有运行 GPU 解码、硬件或训练吞吐测试。

## 官方原文与代码

- [上游 README · 固定提交](https://github.com/webdataset/webdataset/blob/e0953f9bba17b416d5792d5a263b171c266e78be/README.md)
- [上游详细文档](https://github.com/webdataset/webdataset/blob/e0953f9bba17b416d5792d5a263b171c266e78be/docs/index.md)
- [Python 管线入口](https://github.com/webdataset/webdataset/blob/e0953f9bba17b416d5792d5a263b171c266e78be/src/webdataset/compat.py#L353-L426)
- [TAR 解包与按键分组](https://github.com/webdataset/webdataset/blob/e0953f9bba17b416d5792d5a263b171c266e78be/src/webdataset/tariterators.py#L128-L267)

## 对应 Wiki

- [WebDataset: Sharded Training Data · TAR 分片与流式训练数据](../../wiki/entities/webdataset.md)

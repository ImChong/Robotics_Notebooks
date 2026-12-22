# PanoEnhance-10K

- **发布页：** <https://huggingface.co/datasets/Sofilyzia/PanoEnhance-10K>
- **版本：** [b7167a7f7f3dcf96806007348a26e021c60bf335](https://huggingface.co/datasets/Sofilyzia/PanoEnhance-10K/tree/b7167a7f7f3dcf96806007348a26e021c60bf335)
- **许可：** CC BY-SA 4.0，每条记录保留原始照片与摄影者归属
- **相关资料：** [360°-JEPA 论文](../papers/360-jepa.md) · [源码归档](../repos/360-jepa.md)
- **核对日期：** 2026-12-22

从 Panoramax 的 3,140 条采集序列抽取 10,000 张户外全景，按采集序列划分 8,000 / 1,000 / 1,000 张。每张叠加合成雨、雾及相机噪声三个版本，共 30,000 对。作为合成辅助的径向深度来自 Depth Anything V2 的估计值。参考图像保留原始采集瑕疵、隐私模糊和已有天气。360RepBench 用于评测冻结特征的恢复能力。

无需授权登录即可读取数据卡和文件清单。公开仓提供压缩包、JSONL 划分清单、校验文件及重放工具。匿名范围请求验证 `test-000.zip` 可取得字节（HTTP 206），未下载全量数据。

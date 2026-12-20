# Google GNM Prediction 原始发布 / GNM Prediction Release

- **发布者：** Google
- **日期：** 2026-12-17（官方仓库公告）。
- **原文：** https://google.github.io/GNM/prediction/index.html
- **代码：** https://github.com/google/GNM/tree/90ba15b0d4ab97c32414a363463f66e8e9215b18/gnm/prediction
- **权重：** [GNM v4](https://huggingface.co/google/gnm-v4)、[GLR v4](https://huggingface.co/google/glr-v4)、[GMR v4](https://huggingface.co/google/gmr-v4)；OpenXR 转换器由官方加载器下载。
- **许可证：** Apache-2.0（官方发布代码及模型资产；不代表拍摄人物授权或发布原始扫描训练集）。
- **核对范围：** 官方项目页与固定版本的 Prediction README、GLR/GMR 模型卡、OpenXR 转换模型卡和完整视频拟合入口；静态核对，未下载大权重或执行推理。团队单列的 Prediction 技术报告尚未发布，不把七月 Head 报告当替代。
- **通读：** 已完成

## 可复现范围

视频入口按单人场景加载 v4，依次组装 ROI 跟踪、关键点、相机初值、GMR、PnP、JAX 优化，再渲染覆盖视频；OpenXR 映射另调 API。官方项目页样片注明合成来源，不能据此声称通用手机实拍均达到相同精度或速度。

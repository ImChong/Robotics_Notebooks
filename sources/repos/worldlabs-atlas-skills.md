# World Labs Atlas Skills：单图到高斯场景的客户端示例

- **代码：** [worldlabsai/skills 固定提交](https://github.com/worldlabsai/skills/tree/6cdb6b9d7af60cc3f92df3a6ace05db8adbe7c04)，Apache-2.0。许可针对本仓库，不代表开放 Atlas 服务端或权重。
- **项目页与接口：** [Viewfinder 与 Atlas API 归档](../sites/worldlabs-atlas-viewfinder.md)
- **示例：** [陶艺工作室完整请求与结果说明](https://github.com/worldlabsai/skills/blob/6cdb6b9d7af60cc3f92df3a6ace05db8adbe7c04/skills/atlas-splats/references/example.md)
- **核对日期：** 2026-12-05
- **核对范围：** atlas-splats 说明、scene / example / conventions 三份参考与配套请求 JSON。
- **通读：** 已完成

## 可复现边界

官方示例在一次单图相机与深度估计之后走三轮新视角，保留原图和九个生成视角，全部为 1280×720 且带深度，送入单次拟合。作者报告 SPZ 约 32 MB、200 万个 splat，重建耗时约 18 分钟，不是截图中树荫场景的测量。示例中门后的空间由模型生成，跨视角不一致的一帧被剔除并重做后续视角；不能将扩展部分视作独立实测。客户端示例走上传、异步生成、等待和下载路径，需要云服务；此次未实际调用。

# World Labs Atlas Viewfinder：官方产品和 API 工作流

- **项目页：** [Atlas](https://worldlabs.ai/atlas)
- **应用：** [Viewfinder](https://atlas.worldlabs.ai/workflows/viewfinder/new)，进入编辑器需要登录。
- **API：** [Build a scene from images](https://docs.atlas.worldlabs.ai/build-a-scene)、[Make splats](https://docs.atlas.worldlabs.ai/scene-to-splats)、[splats2Mesh](https://docs.atlas.worldlabs.ai/api-reference/splats2-mesh)
- **预览与渲染：** [Frameboy](https://worldlabs.ai/blog/atlas-realtime)、[Web / Spark](https://docs.atlas.worldlabs.ai/rendering-with-spark)
- **代码：** [World Labs 官方工作流和示例请求](../repos/worldlabs-atlas-skills.md) 可查；未见 Viewfinder 应用源码、Atlas 模型训练实现或权重下载。
- **核对日期：** 2026-12-05
- **核对范围：** Atlas 产品页全文（Viewfinder、Chisel、网格与 API）、Build a scene / Make splats 工作流正文、网格任务关键请求与输出字段、Frameboy 公开说明和 Spark Web 接入文档。
- **通读：** 已完成

## 输出与适用范围

1. 带位姿的观测来自单图或多图；指定额外相机生成 RGBD 时，未见表面由模型补全。保留原始图和生成帧的来源，不能用同一批生成图作为几何真值。
2. 一条路径用相机轨迹渲染成视频；另一条用筛选后的多视图拟合 SPZ。SPZ 可下载后交给 Spark 浏览，也可另行调用网格任务，后者从渲染可见面估计网格；接口可选拟合直立碰撞盒并另存 GLB，不等同于产品演示里的任意 collider。
3. Frameboy 给 Viewfinder 提供云端实时新视角预览，不等于整场景拟合可实时完成，也不等同于浏览器本地渲染已有 splat。
4. 本次只读公开材料，不登录、发生成任务或消耗额度；未验证截图示例的具体资产、导出档位或浏览器性能。

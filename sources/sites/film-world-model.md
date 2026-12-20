# Film World Model 官方演示 / Film World Model Project and Interactive Console

- **原文：** [项目主页](https://filmworldmodel.github.io/) · [交互控制台](https://filmworldmodel.github.io/#console) · [技术详情](https://filmworldmodel.github.io/#technical)
- **核对范围：** 主页作者、导航、方法、样例与结果、引用和代码提示；交互页五个预置场景、时间轴、代理/成片切换与机位说明；静态核对公开页面脚本中对应的回放与时间映射逻辑。
- **通读：** 已完成
- **网页实现依据：** [app.js](https://filmworldmodel.github.io/app.js) 用当前视频时间更新场景，并在镜头断点之间分段线性映射；[world-scenes.js](https://filmworldmodel.github.io/assets/world/world-scenes.js) 列出原始场景时间及成片镜头边界；[world-renderer.js](https://filmworldmodel.github.io/assets/world/world-renderer.js) 使用既有轨迹数据渲染浏览器视窗。代理可按场景时间对齐，成片仅按镜头对齐，细粒度动作时序会偏移。
- **开放状态（2026-12-20）：** Code 是审核提示弹窗，不是仓库链接。可查的前端和已生成的片段不是小说编译器、Blender 生成工程、视频模型权重或全量评测数据；没有以页面回放宣称复现。

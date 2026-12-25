# C4RT 官方项目页

- **类型：** 官方项目页
- **项目主页：** <https://c4rt-project.github.io/>
- **论文：** [arXiv:2612.29812v1](https://arxiv.org/abs/2612.29812v1) · [项目页 PDF](https://c4rt-project.github.io/paper.pdf) · [论文归档](../papers/c4rt-arxiv-2612-29812.md)
- **核验日期：** 2026-12-25
- **核对范围：** 页面 HTML、作者与机构、几何、3D 跟踪、任意起始帧、全局场景、遮挡补全、单图、任意解码分辨率展示；核查 Code/Model 按钮与官网静态站 GitHub 树。
- **通读：** 已完成
- **源码：** Code 和 Model 均为禁用的 Coming soon 按钮；[官网静态仓](https://github.com/c4rt-project/c4rt-project.github.io/tree/0eded53c94ea599e6c056529b14dc0838c8d7412) 含 index.html、js/app.js、js/viewer.js 和预计算展示资源，不包含模型训练/推理实现。app.js 加载预计算数据、查看器、示例切换及播放；这不是从用户视频运行模型的接口。
- **权重、数据与许可：** 未找到开放模型、完整训练集或模型许可；Hugging Face 模型/数据集按 C4RT 搜索未返回条目。公开可观看的交互结果不等同允许商用或独立复现。
- **对 wiki 的映射：** [C4RT](../../wiki/entities/paper-c4rt.md)

项目展示可从相机背面旋转观察彩色表面点，并播放同一表面点的跨帧对应；这些是作者预计算的推断结果。被遮挡面的几何和运动不能被解释为独立传感测量。未运行模型或验证展示外的输入。

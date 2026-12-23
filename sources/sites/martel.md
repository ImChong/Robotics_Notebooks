# World Labs · Martel 官方博客与交互演示

- **类型：** 官方技术博客 / 项目页
- **官方入口：** [Martel: A Persistent 3D World Generator](https://worldlabs.ai/blog/martel)
- **发布：** 2026-12-21，署名 Martel Team, World Labs。团队分工及报告作者见 [技术报告归档](../papers/martel_arxiv_2612_35454.md)。
- **核对范围：** 博客全文、演示说明、[Agentic 3D](https://worldlabs.ai/blog/martel#agentic-3d)、技术报告与团队区、页头页脚及公开资源入口。
- **通读：** 已完成
- **开放状态（2026-12-23）：** 博客、报告及交互演示公开。页面未列 Martel 训练或推理源码、权重、训练数据、公开生成 API 或演示资产的独立下载与复用许可。参见 [公开资源核查](../repos/martel.md)。
- **wiki：** [Martel](../../wiki/entities/paper-martel.md)

## 博客提供的证据

- 单块浏览、室外漫游和室内房屋为预生成案例。博客声明七个室外世界的天空、天气和远景为展示另行添加。页面也公开了 [室外飞行视频](https://wlt-ai-cdn.art/martel/assets/worlds/261215/previews-261220/01-castle.mp4) 和 [重光照视频](https://wlt-ai-cdn.art/martel/assets/city-relight/261212/videos-261216/side-street.mp4)。
- 地图编辑演示局部重建。三维对象编辑从命中的体素单元扩展连通区域，可在渲染时变换所选高斯。塔楼移位后对空缺的重新生成是独立操作。
- Agentic 3D 小节讨论生成视图、编写建模代码与直接生成三维场景三条路线。把三者交给智能体编排属于作者提出的后续方向。

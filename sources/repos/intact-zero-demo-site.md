# RoboParty INTACT-Zero 官方演示网站仓库

- **仓库：** <https://github.com/Roboparty/INTACT-Zero>
- **项目页：** <https://roboparty.github.io/INTACT-Zero/>
- **固定提交：** <https://github.com/Roboparty/INTACT-Zero/tree/fe1ee9573e324a710b997a5e193bb4ac4febc4ec>
- **许可证：** Apache-2.0（仅核对站点仓许可证，不意味着未发布训练数据、策略权重或第三方媒体许可相同）
- **核对范围：** README、index.html、assets/js/main.js、LICENSE、.github/workflows/pages.yml 与固定初始提交全部 48 文件清单；未运行机器人、未逐帧检查 MP4。
- **通读：** 已完成

[初始提交](https://github.com/Roboparty/INTACT-Zero/commit/fe1ee9573e324a710b997a5e193bb4ac4febc4ec) 含静态网页、品牌和 CSS 字体、播放器、海报、5 段实测长视频、8 段预览以及 4 段仿真视频。没有策略模型或训练部署程序。[Pages 工作流](https://github.com/Roboparty/INTACT-Zero/blob/fe1ee9573e324a710b997a5e193bb4ac4febc4ec/.github/workflows/pages.yml) 将 index.html、.nojekyll、assets、media 复制至静态站再部署，不运行模型或评测；[播放器 JS](https://github.com/Roboparty/INTACT-Zero/blob/fe1ee9573e324a710b997a5e193bb4ac4febc4ec/assets/js/main.js) 提供筛选、语言切换、章节与播放速度和媒体路径。Sim Data 按钮提供媒体预览而不是可下载训练轨迹。

- [项目官网核对](../sites/intact-zero-official.md)
- 对 wiki 的映射：[INTACT-Zero](../../wiki/entities/intact-zero.md)

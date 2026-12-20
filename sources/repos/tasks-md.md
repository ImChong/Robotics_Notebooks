# Tasks.md 官方仓库 / Tasks.md Upstream Repository

- **上游：** https://github.com/BaldissaraMatheus/Tasks.md
- **版本：** [3.3.0](https://github.com/BaldissaraMatheus/Tasks.md/releases/tag/3.3.0)，提交 `8f43374183fb4f1f7bd465b04b85ae4bde834827`，MIT。
- **镜像入口：** https://hub.docker.com/r/baldissaramatheus/tasks.md
- **核对范围：** 通读上游 README、2.x→3.x 迁移文档、键盘快捷键及 3.3.0 发布说明；核查同一提交的入口脚本、Dockerfile、Koa 后端和 SolidJS 前端拖动、标签与日期处理。
- **通读：** 已完成

## 一手证据

- [README](https://github.com/BaldissaraMatheus/Tasks.md/blob/3.3.0/README.md)描述任务文件、泳道目录、子目录看板、Docker 挂载、PWA 与路径限制。
- [迁移文档](https://github.com/BaldissaraMatheus/Tasks.md/blob/3.3.0/migration-guide.md)区分旧标签/图片链接和 3.x 语法；[键盘文档](https://github.com/BaldissaraMatheus/Tasks.md/blob/3.3.0/KEYBOARD_SHORTCUTS.md)列出卡片定位、跨列移动和编辑。
- [前端](https://github.com/BaldissaraMatheus/Tasks.md/blob/3.3.0/frontend/src/App.jsx#L834-L876)与[后端](https://github.com/BaldissaraMatheus/Tasks.md/blob/3.3.0/backend/server.js)表明：跨列移动对应文件重命名，手工排序、标签颜色和本地图片不只存在任务 Markdown 内。
- **本地功能核验：** 使用锁定依赖和空白临时目录启动 Koa，验证创建卡片、跨列移动、正文保留、读取新列和排序持久化；未测试浏览器、容器或多人并发。

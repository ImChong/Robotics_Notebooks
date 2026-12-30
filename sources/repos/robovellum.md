# RoboVellum · 机器人全栈交互学习手册

- **原文：** [官方 README](https://github.com/Kane1440/RoboVellum/blob/754019f7e9ddd4e71ed2a1db27456ec1d26275d5/README.md) · [使用指南](https://github.com/Kane1440/RoboVellum/blob/754019f7e9ddd4e71ed2a1db27456ec1d26275d5/GUIDE.md)
- **项目页：** https://kane1440.github.io/RoboVellum/#/paths
- **代码：** https://github.com/Kane1440/RoboVellum
- **日期：** GitHub API 仓库创建 2026-12-28 09:44 UTC，最后推送 12-29 01:46 UTC，固定 commit 754019f7e9ddd4e71ed2a1db27456ec1d26275d5。
- **核对范围：** 完整 README、GUIDE、跨语言回放说明、固定仓库树、package.json、应用路由、案例注册/控制案例实现、测试入口及统计开关；静态语法检查，执行原始 PID 与有限时域 LQR 纯 JS 逻辑 5 项断言；未构建整站或做浏览器全量测试。
- **通读：** 已完成
- **映射：** [RoboVellum](../../wiki/entities/robovellum.md)

8 个知识方向，72 个案例和72个动画实验，8 类40款教学三维机器人，6条专项路线和8个项目。项目将知识点数据与算例函数、图表、交互机构模型分开：src/library.js、src/road.js、src/cases、src/lab.js、src/robots.js、src/kinematics.js；src/app.js route 根据 hash 分配课程、图鉴、项目、工作台。src/cases/define.js 登记输入范围、列名、run 函数，单个案例可导出脚本。tools/build.mjs 生成 docs 和离线版。用户指南说明在线正式域名有 Umami 与 CounterAPI 访问统计，本地和离线无请求，GPC/DNT 停用；进度与收藏使用本地存储。源码公开可读，但 GitHub license=null，根目录 LICENSE 请求404，字体及依赖有第三方许可，不能等同于 OSI 开源授权。

固定源直接运行 cases/control.js 的 PID（Kp=12、Ki=3、dt=5 ms）六组，Kd=3 的超调15.142%、调节1.985 s；Kd=5 超调7.049%但6s窗口末仍未收敛。有限时域 LQR 8步、Q=1、R=4，终端 F=0 时末步增益0，F=5 时5/9，5项断言通过。是教学模型的本地纯逻辑检查，非真实轴环实验。

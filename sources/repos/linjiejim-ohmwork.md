# linjiejim/ohmwork

- **类型：** repo / teaching site
- **源码：** <https://github.com/linjiejim/ohmwork>
- **快照：** [b49139e](https://github.com/linjiejim/ohmwork/tree/b49139e0311418ed7fa8a91acd6489f73ebf5a0c)
- **项目：** [课程站归档](../courses/ohmwork-electronics-course.md)
- **核对日期：** 2026-11-29
- **许可：** [MIT](https://github.com/linjiejim/ohmwork/blob/b49139e0311418ed7fa8a91acd6489f73ebf5a0c/LICENSE)，README 明示课程文字与插图亦按 MIT。
- **沉淀到 wiki：** [Ohmwork](../../wiki/entities/ohmwork.md)

| 文件 | 分工 |
|------|------|
| `src/main.tsx` / `src/App.tsx` | React 挂载与课程、工具、速查路由 |
| `src/curriculum/curriculum.ts` | 阶段、章节、课节元数据，含标题、难度与时长 |
| `src/site/lesson-modules.ts` / `src/site/LessonPage.tsx` | 为指定课节找到 MDX 模块并按需加载、展示和标记完成 |
| `src/widgets/basics/OhmsLawLab.tsx` / `src/lab/Lab.tsx` | 电压与电阻滑块的变化传给 React 状态；同一线性电阻模型更新读数、图和工作点 |
| `src/curriculum/progress.ts` | 以 `ohmwork:done` 写入浏览器本地存储 |
| `vite.config.ts` / `src/site/seo.ts` | 编译课程和交互组件，按路径写 HTML 外壳与 sitemap |

实际运行入口：`npm ci` 后 `npm run dev`，或 `npm run build` 后 `npm run preview`。构建的深链 HTML 提供页面元数据；互动正文仍依赖 JavaScript。

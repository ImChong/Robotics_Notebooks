# Nobody：浏览器端交互式虚拟人物

- **类型：** repo
- **作者：** Ediz Ege Mercan
- **链接：** [官方代码](https://github.com/EddizEge/nobody/tree/92cc8d2ab8a786dc62e78721d5c5da79521201b8) · [作者展示](https://lab.edizegemercan.com/posts/nobody/) · [互动入口](https://lab.edizegemercan.com/play/nobody/)
- **日期：** 2026-12-28（固定 main 提交 92cc8d2）
- **许可：** MIT；第三方声明列出 LTC reference code、PCG3D 等，应保留对应版权声明。
- **核对范围：** 2026-12-28 实际克隆固定提交；完整 README、LICENSE、THIRD_PARTY_NOTICES、package.json、vite.config.ts、tools/count-lines.mjs、src/yas/yas.ts；核对页面/场景 Worker、网格、光谱颜色和物理求解器的关键路径与调用。未运行浏览器或完整打包。作者展示页仅核对 README 提供链接，未逐页通读，故不作为独立原文归档。
- **通读：** 已完成

Node 24.24.0 执行官方只读计数脚本，得到 17,477 行、392 个可达文件（112 WGSL/276 TS/4 CSS），与 README 一致；直接导入无外部依赖的原始 src/yas/yas.ts，在 Node 的 TypeScript 类型擦除下检查四个锚点权重和年龄映射、0–100 岁按 0.1 递增的权重非负且和为 1，以及 58 岁混合值；全部通过。没有安装项目依赖、运行构建或 GPU shader，也未访问远端展示。README 的 165k 顶点、51,855 四面体、197,162 根毛发、34,800 水粒子、3.3 MB 单 HTML、硬件表现均为作者所述。物理配置 h=1/480 s，弱卡静止时合并求解子步，不能理解为任何设备渲染 480 FPS。生成肖像和测量脚本未发布，只有数据表进入代码，不能独立重建测量过程。
- **对应节点：** [Nobody](../../wiki/entities/project-nobody-webgpu.md)

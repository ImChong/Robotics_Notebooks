# Awesome-Physical2RSI

- **类型：** repo（综述配套文献库）
- **代码：** <https://github.com/Physical2RSI/Awesome-Physical2RSI>
- **论文：** <https://arxiv.org/abs/2610.29677>；[论文归档](../papers/physical-ai-rsi-survey_arxiv_2610_29677.md)
- **项目页：** <https://physical2rsi.github.io/>；[网页归档](../sites/physical2rsi.md)
- **核对范围：** 2026-12-31 核对官方 README 中综述框架、R1/R2、资源分类、仓库结构与许可；核对 LICENSE、package.json、data/references.json（380 条）实际可获取。未将文献逐篇阅读计入本仓核对。
- **通读：** 已完成
- **许可：** MIT 适用于原创网页代码及技术文档；综述图表、摘要文字及第三方出版物仍有各自版权或许可。
- **开放状态：** 参考数据、网站代码、生成/维护/检查脚本；不是训练、推理、部署机器人策略的仓库。
- **映射：** [论文详情](../../wiki/entities/paper-physical-ai-rsi-survey.md)

## 结构与入口

- `data/references.json`：共享文献元数据；核对时 380 条。
- `site/`：网站样式和浏览器代码。
- `assets/`：展示图、插画和来源说明。
- `tools/`：生成 README、验证文献库、构建预览。
- `package.json`：Node.js ≥22；`npm run check` 运行目录测试及校验，`npm run build` 构建网站；这些是网站维护入口，不是机器人训练调用链。

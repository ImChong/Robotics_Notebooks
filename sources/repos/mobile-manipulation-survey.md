# captain-robotics/mobile-manipulation-survey：综述项目站点代码

- **仓库：** <https://github.com/captain-robotics/mobile-manipulation-survey>
- **项目页：** <https://captain-robotics.github.io/mobile-manipulation-survey/>
- **论文：** <https://arxiv.org/abs/2612.37522>
- **固定提交：** <https://github.com/captain-robotics/mobile-manipulation-survey/tree/8d3d00494bd752feec88e97c8c1a83265b0c4a3c>
- **许可：** 固定版本根目录未见 LICENSE；公开代码可阅读不等于授予任意再分发许可。
- **核对范围：** 固定提交文件树、双语 README、index.html 脚本入口、app.js 初始化/目录与图表加载、sec6-benchmarks.js 评测可视化入口、scripts/build_data.py 数据构建入口、data/appendices-bc.js、站点检查 workflow。未逐行读取所有绘图模块或第三方资产，不将其标注为机器人控制实现。
- **通读：** 已完成

## 站点架构

- [index.html](https://github.com/captain-robotics/mobile-manipulation-survey/blob/8d3d00494bd752feec88e97c8c1a83265b0c4a3c/index.html) 加载 sec6-benchmarks.js、app.js 与附录显示脚本。
- [app.js](https://github.com/captain-robotics/mobile-manipulation-survey/blob/8d3d00494bd752feec88e97c8c1a83265b0c4a3c/app.js#L4067)：init() 并行 fetch papers.json、tables.json、timeline-nodes.json；建立文献 ID 词典、叠加时间线映射、renderDatasetGroups/renderBenchmarksTable/renderIndustryTable 初始化视图，按可见性动态加载交互图脚本。
- [sec6-benchmarks.js](https://github.com/captain-robotics/mobile-manipulation-survey/blob/8d3d00494bd752feec88e97c8c1a83265b0c4a3c/sec6-benchmarks.js) 注册 initSection6Studio，按能力和本体展示已汇总的结果；未启动所引用机器人评测。
- [scripts/build_data.py](https://github.com/captain-robotics/mobile-manipulation-survey/blob/8d3d00494bd752feec88e97c8c1a83265b0c4a3c/scripts/build_data.py) 读取 Overleaf LaTeX/BibTeX（可选编辑注释快照）生成 papers.json 与 tables.json，并检查表内 citation ID 是否在文献库。它需要作者导出的源文件，而非训练数据。
- [survey-pages.yml](https://github.com/captain-robotics/mobile-manipulation-survey/blob/8d3d00494bd752feec88e97c8c1a83265b0c4a3c/.github/workflows/survey-pages.yml) 校验 HTML/CSS、app.js 语法、三个 JSON 解析、部署 shell 语法及封面图片。此处的 CI 不检查机器人行为。

- [项目页归档](../sites/mobile-manipulation-survey.md) · [论文归档](../papers/whole_body_coordination_mobile_manipulation_arxiv_2612_37522.md)。

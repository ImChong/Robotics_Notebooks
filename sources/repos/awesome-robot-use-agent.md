# Awesome Robot Use Agent

- **原始链接：** <https://github.com/kairunwen/Awesome-Robot-Use-Agent>
- **项目页：** <https://kairunwen.github.io/Awesome-Robot-Use-Agent/>
- **核对版本：** [66ce082](https://github.com/kairunwen/Awesome-Robot-Use-Agent/tree/66ce082199484e829279a7beb212ed72f35e5cba)（2026-12-28；2026-12-29 核对）
- **核对范围：** 官方 README、CONTRIBUTING、网站 README、源码构建入口 website/build.py、网站过滤及元数据的实现、Pages 工作流与许可证；整份资源目录由官方 parser 读取并构建。引用条目是外部研究线索，不把逐个外链论文算作本次通读，也不递归收录。
- **通读：** 已完成
- **许可证：** [MIT](https://github.com/kairunwen/Awesome-Robot-Use-Agent/blob/66ce082199484e829279a7beb212ed72f35e5cba/LICENSE)；各第三方图片、论文、代码、数据和权重另按原权利人条款。
- **源码坐标：** [website/build.py](https://github.com/kairunwen/Awesome-Robot-Use-Agent/blob/66ce082199484e829279a7beb212ed72f35e5cba/website/build.py)、[website/app.js](https://github.com/kairunwen/Awesome-Robot-Use-Agent/blob/66ce082199484e829279a7beb212ed72f35e5cba/website/app.js)、[网站构建指南](https://github.com/kairunwen/Awesome-Robot-Use-Agent/blob/66ce082199484e829279a7beb212ed72f35e5cba/website/README.md)。
- **本地复核：** 在独立 checkout 中安装官方 website/requirements.txt，运行 `python3 website/build.py` 构建 848 项 catalogue entries；`python3 -m unittest discover -s website -p 'test_*.py'` 共 19 项通过；页面结构解析复核论文 479、基准 140、开源工具 122、演示 64、文章 14、学习资源 8、博客 9、相关链接 12，以及带 code 标记 464、带 data 标记 95（标记口径，不代表可运行）。
- **证据边界：** 静态策展目录与网站构建，不是模型或统一运行评测平台；未刷新联网指标、未执行浏览器交互测试、未运行条目关联的机器人系统。
- [项目页核对记录](../sites/awesome-robot-use-agent.md)
- [对应详情](../../wiki/entities/awesome-robot-use-agent.md)

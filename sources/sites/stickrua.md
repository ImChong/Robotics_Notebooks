# StickRUA 官方项目页及展示数据

- **入口：** [StickRUA](https://stickrua.github.io/) · [网页展示仓（公开）](https://github.com/stickrua/stickrua.github.io) · [论文](https://arxiv.org/abs/2612.50021v1)。
- **核对日期：** 2027-01-01。
- **范围：** 官方 HTML、项目作者/机构、公开仓 API 元数据、展示目录脚本、首例嵌入运动轨迹 JSON、播放器代码片段；未逐例看视频或逐行读网站所有脚本。
- **发布边界：** 展示轨迹和网页脚本可访问，不是 StickMimic 策略训练、控制器部署、完整评测日志或模型权重。项目页只提供论文入口，没有训练仓或模型下载；查询 stickrua/StickRUA、AGIBOT-World/StickRUA 返回404，不推断其他私有仓。展示仓根 LICENSE 返回404，复用前需确认。
- **目录独立审计：** [catalog.js](https://github.com/stickrua/stickrua.github.io/blob/main/site-assets/catalog.js) blob 85f57a621e20f98362bf072a4c7f8e1acfb6b2a0；解析得到18个演示、25段轨迹、17,259帧，均50fps。7种展示类别（绘写3、动态3、地形2、物体交互2、场景导航3、精确控制2、多阶段3），不是论文6类试验数据或被测任务数量。首例 [轨迹HTML](https://github.com/stickrua/stickrua.github.io/blob/main/site-assets/demos/%E5%86%99%E5%AD%97/00%20%E5%9C%A8%E5%89%8D%E9%9D%A2%E7%9A%84%E6%9D%BF%E5%AD%90%E4%B8%8A%E7%94%BB%E4%B8%80%E4%B8%AA%E7%81%AB%E6%9F%B4%E4%BA%BA.html) blob e273aed5e94c1355b07afccfcc21640f7e2f6288；JSON有851帧、每帧6个位置三元组与四元数四元组，全部有限数，最大单位四元数范数偏差4.44e-16，fps=50；并未证明速度、可行性、真机测量或控制回放。
- [trajectory.js](https://github.com/stickrua/stickrua.github.io/blob/main/site-assets/trajectory.js) 的展示代码读取上述 JSON 并投影绘图；figure-eight 分支另反转侧向路径与航向以保持右手挥动。因此不能把展示动画逐帧当独立原始实机日志。

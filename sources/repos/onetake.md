# onetake：一镜到底的程序化动效

- **作者：** Patrick Tian（官方站署名 Yang Tian / Patrick Tian，作者社媒 @paojiaofty；泡椒肥汤圆）。
- **代码：** <https://github.com/feitangyuan/onetake>
- **固定版本：** [10ca725](https://github.com/feitangyuan/onetake/tree/10ca725efa17697e31fd48394df0921b18509d97)
- **项目站：** <https://onetakemotion.com/>
- **许可：** [PolyForm Noncommercial 1.0.0](https://github.com/feitangyuan/onetake/blob/10ca725efa17697e31fd48394df0921b18509d97/LICENSE)，非商业用途；Pro 另有商业许可和部分案例的完整工程。公开源码不等于可商用。
- **核对范围：** 固定提交的 README、SKILL.md、许可证、UI reel 参考以及 render.py、probe.py、verify_promo.py、legible.py 关键调用与检测实现，另核官方站的免费／Pro 边界。
- **通读：** 已完成

## 复核

源码把构图渲染和验收分离。渲染按时间 seek、截图、编码；验收从视频音画和浏览器中的元素轨迹取不同证据，不是单纯通过视频识别镜头。隔离执行 probe.py 的纯连续性评分函数，用 4 个合成轨迹验证：硬替换 0.0，有运动承接 1.0，仅点追踪无分，画面不变 1.0（零边界）；未安装 Skill，未跑浏览器或完整视频渲染。

## 对 wiki 的映射

- [onetake 工程详情](../../wiki/entities/onetake-motion.md)

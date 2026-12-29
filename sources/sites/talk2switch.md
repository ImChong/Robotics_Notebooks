# Talk2Switch / SHINE 项目页

- **项目：** https://geyi-fan.github.io/Talk2Switch/
- **论文：** https://arxiv.org/abs/2612.37610v2
- **核对范围：** 2026-12-29 读取官方页面 HTML、真人机评分渲染数据 [real-main.js](https://geyi-fan.github.io/Talk2Switch/real-robot/real-main.js?v=4)，页面的 Code / Benchmark 无可点击 URL。MIT 许可声明指项目页，不能推断模型与 benchmark 代码许可。
- **通读：** 已完成
- **映射：** [Talk2Switch](../../wiki/entities/paper-talk2switch.md)

Real-robot evaluation 独立试验（每情景5次）显示语音执行、暂停恢复、持物改目标、物体复位、澄清、延后执行、非命令处理的 interaction 分别 5,5,5,5,4,3,4 / 5，target 分别 4,4,4,3,3,2,4 / 5。合计 31/35 interaction，24/35 target；独立 concurrent QA 5/5。仅持物改目标、物体复位、延后执行报告指令成功 4/5、3/5、2/5。演示视频不是上述独立试验本身，页面未提供完整语音对照和训练/评测附录。

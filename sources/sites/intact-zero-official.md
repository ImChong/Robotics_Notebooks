# INTACT-Zero：RoboParty 官方零样本 Sim2Real 真机演示

- **类型：** site / 官方演示
- **机构：** 机器人派对（RoboParty）Lab
- **项目页：** <https://roboparty.github.io/INTACT-Zero/>
- **官方展示仓：** <https://github.com/Roboparty/INTACT-Zero>
- **固定版本：** [fe1ee9573e324a710b997a5e193bb4ac4febc4ec](https://github.com/Roboparty/INTACT-Zero/tree/fe1ee9573e324a710b997a5e193bb4ac4febc4ec)（2026-12-23 12:57:08 UTC）
- **入库日期：** 2026-12-23
- **核对范围：** 通读官网全部可获得的双语正文（Overview、Sim-to-Real Demos、Co-Training、One More Thing、Uncut Archive），固定提交 README、完整 index.html、assets/js/main.js、LICENSE、Pages 工作流；核对初始提交 48 文件清单。媒体章节和原速标注取自官方页面与 JS，未逐帧观看全部 MP4、未运行策略或真机；作者社交平台原帖不可访问。
- **通读：** 已完成

## 官方原始材料

- [官网](https://roboparty.github.io/INTACT-Zero/) 报告策略约 18M 参数，每任务 500–1,000 条纯仿真轨迹，零真机数据微调，RTX 5060 策略推理约 5 ms。未给出端到端闭环延迟与控制频率。
- [固定 README](https://github.com/Roboparty/INTACT-Zero/blob/fe1ee9573e324a710b997a5e193bb4ac4febc4ec/README.md) 只含项目标识、主页、许可证及海报。完整 [原始 HTML](https://github.com/Roboparty/INTACT-Zero/blob/fe1ee9573e324a710b997a5e193bb4ac4febc4ec/index.html) 是作者演示材料，并非本次独立复现实测。
- [播放器](https://github.com/Roboparty/INTACT-Zero/blob/fe1ee9573e324a710b997a5e193bb4ac4febc4ec/assets/js/main.js) 的 COTRAIN_VERSIONS、ROLLOUTS 给出视频 URL、标签、机型、时长和章节。Sim Data 按钮实际打开四段仿真 MP4（积木 31 s、魔方 16 s、插笔 8 s、耳机 22 s），不是结构化数据集。
- [展示站点源码核对](../repos/intact-zero-demo-site.md) 记录开源边界。

## 任务实录与边界

| 录像 | 作者标注任务、本体、时长 | 播放器章节 |
|---|---|---|
| [jepa_eval.mp4](https://roboparty.github.io/INTACT-Zero/media/rollouts/jepa_eval.mp4) | 字母积木排列，双臂 AgileX Piper，19:37 | 00:04 静态重置；03:13 双对反序 EJ AP；16:30 真人干扰 |
| [cube_eval.mp4](https://roboparty.github.io/INTACT-Zero/media/rollouts/cube_eval.mp4) | 双臂魔方单面旋转，Piper，20:11 | 00:02 前侧、04:04 俯视 A、06:52 俯视 B；机位不是独立任务或政策输入证据 |
| [pen_eval.mp4](https://roboparty.github.io/INTACT-Zero/media/rollouts/pen_eval.mp4) | 白板笔立式插杯，Piper，11:50 | 00:00 蓝笔、01:58 红笔、05:02 黑笔、10:28 多笔连续清台 |
| [airpods_rollout.mp4](https://roboparty.github.io/INTACT-Zero/media/rollouts/airpods_rollout.mp4) | 耳机入仓合盖，天机 Gento Luna V3.0，03:37 | 00:00 第一轮；00:52 中段重置；02:24 后段实测 |
| [cotrain_3tasks.mp4](https://roboparty.github.io/INTACT-Zero/media/rollouts/cotrain_3tasks.mp4) | 一套约 18M 三任务联合训练策略，双臂 Piper，06:42 | 00:02–02:17 魔方；02:29–03:52 插笔；04:05–06:42 字母排列 |

联合实录明确标为 Uncut Multi-Trial：连续录制不等于每种任务仅尝试一次。Luna V3 演示不属于 Piper 三任务联合测试。作者还标注魔方重抓重试 39 s、积木真人扰动追踪 32 s、魔方自主连转纠错 42 s。未公布统计分母或成功率。

## 公开状态与不可验证项

2026-12-23 检索官网、GitHub、arXiv 和 Hugging Face，未找到 INTACT-Zero 独立论文、策略训练部署源码、权重、训练配置或结构化轨迹。[作者个人主页](https://davidsunok.github.io/) 仍列已发表的 INTACT 和 SADL；[作者 12 月 23 日 X 帖链接](https://x.com/DavidSunok47/status/2135715950850867289) 本次未能读取，不据其作技术结论。未证实本项目就是 12 月 13 日所称彻底解决 JEPA 的新成果。旧 [INTACT 规范仓](https://github.com/zju3dv/INTACT-JEPA) 与 [论文](https://arxiv.org/abs/2607.26056) 是前序相关工作，不移植其架构、动作接口、统计结果和权重充当 INTACT-Zero 证据。

- 对 wiki 的映射：[INTACT-Zero](../../wiki/entities/intact-zero.md)；[前序 INTACT](../../wiki/entities/paper-intact.md)。

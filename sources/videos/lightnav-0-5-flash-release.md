# LightNav-0.5 Flash 官方发布与演示（2026-12-22）

- **机构：** 亮源新创（Light Origins）
- **发布日期：** 2026-12-22，原帖发布于 UTC 03:12:43。
- **原帖：** <https://x.com/LightOrigins_/status/2135211906105557236>
- **视频：** <https://x.com/LightOrigins_/status/2135211906105557236/video/1>
- **官方嵌入接口：** [X oEmbed](https://publish.twitter.com/oembed?url=https%3A%2F%2Fx.com%2FLightOrigins_%2Fstatus%2F2135211906105557236)（核实完整发布正文与账号）；公开附件经媒体地址取得。
- **核对范围：** 原帖全文（官方 oEmbed 返回），50.433 秒配套视频完整时段逐段检查（720p 下载、每 2 秒采样与字幕 OCR，放大 14–15、34–35、38–39 秒图表逐项核对）。视频 SHA-256 `06df4c6fc4868298e38d8296fbc3f94c55750128ae6ec9eae9ff5d7e03fff2ff`，对应 1280×720 公开 MP4；未将媒体二进制入库。
- **通读：** 已完成
- **核查日期：** 2026-12-22

## 原始材料事实归纳

- 官方原帖明确从 4B 教师蒸馏至 0.8B，保留平均 SR 的 91.7%。未给出蒸馏配方。视频中一台轮式机器人根据文字转向并跟随公园道路。
- 约 34–35 秒雷达图：R2R-CE 79.5/74.1、RxR-CE 85.3/76.9、HM3D v1 80.1/80.0、OVON Seen 63.0/59.5、Synonyms 65.3/60.4、Unseen 58.0/44.5、StopWatch 58.5/53.8、EVT-Bench DT 82.8/75.6（4B/Flash，百分比）。等权复算 71.5625/65.60，保留率 91.668%。图中恰有八个轴，转述九项均值 65.24% 未独立核实。
- 约 14–15 秒、38–39 秒图表为稳态客户端更新频率：Orin Nano 4.99 Hz、Orin NX 5.90 Hz、AGX Orin 11.29 Hz、Thor 20.49 Hz。4B Nano/NX 标叉；未说明硬件型号容量、功耗模式、精度或详细计时边界，不能从图中推导单次前向、端到端时延或电机闭环频率。针孔输入条件未在视频图例中标明。
- **开放核查：** [12-03 官网技术报告](https://www.lightorigins.com/en/blog/lightnav-0.5) 的 Flash 仍为待发布；[GitHub 4B 仓库](https://github.com/lightorigins/LightNav-0.5/tree/676d5f2b889ea1c10aa6ac59487c09b6e2be83cc) 最新提交为导航指令文档更新；[HF 官方组织模型 API](https://huggingface.co/api/models?author=LightOriginsHQ&search=LightNav) 返回 LightNav-0 和 LightNav-0.5，未见 Flash。发布正文指引申请试用，不代表公开下载。未找到 Flash 独立论文、技术文档、完整测试表、权重或源码；若后续发布再补充。
- 以上系作者自报及据图计算，没有独立运行模型或实机。

## 关联

- [Flash 独立详情](../../wiki/entities/lightnav-0-5-flash.md)
- [4B 技术报告归档](../blogs/lightorigins_lightnav_0_5_2026-12-03.md)
- [4B 代码归档](../repos/lightnav-0-5.md) · [4B 模型归档](../models/lightnav-0-5.md)

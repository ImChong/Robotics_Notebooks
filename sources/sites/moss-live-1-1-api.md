# MOSS-Live 1.1 官方模型与实时接口

- **类型：** site
- **模型详情：** [MOSS-Live 1.1](https://platform.moss.cn/docs/models/moss-live-1.1)
- **接入指南：** [实时音视频对话](https://platform.moss.cn/docs/scenarios/moss-live)
- **参考：** [WebSocket](https://platform.moss.cn/docs/reference/moss-live) · [WebRTC](https://platform.moss.cn/docs/reference/moss-live-webrtc) · [用量查询](https://platform.moss.cn/docs/reference/moss-live-usage)
- **版本：** `moss-live-1.1-2026-12-03`（快照 ID）；`moss-live-1.0` 兼容 ID 目前会映射到 1.1，不能拿旧版评测当固定版本结果。
- **核对范围：** 2026-12-31 获取并通读模型详情和场景指南的可读正文及接入例程，接口参考页面已取得作为查阅入口，本次未逐项复核全部字段。公共 SDK 发布包实际核读另见 [归档](../repos/mosslive-sdk.md)。未接入付费服务、未执行真实语音/屏幕任务。
- **通读：** 已完成

## 接口边界

| 接入 | 媒体 | 客户端责任 |
|---|---|---|
| WebSocket `/v1/realtime` | 语音、摄像头与共享屏幕，连续音视频 | 应用采集、编码、播放队列、播报回执、取消；服务端持 API Key |
| WebRTC `/v1/realtime/rtc/grants` | 浏览器双向语音；不承载视频 | 服务端换短期凭证，浏览器 SDK 负责音频与播放反馈 |

WebSocket 先创建会话，收到 `session_attached` 后才开始媒体。输入 PCM 16 kHz 单声道 S16LE，返回语音 PCM 48 kHz 单声道 S16LE；播放时持续收音。文字更新是当前完整文本而不是追加 token。播放确认根据实际播完的分片，而非网络到达。收到 `response.audio.stop` 时停止对应 run/turn、清空队列，回传实际播放进度；它不表示外部程序或设备已经停稳。应用应以另一路执行取消与完成回执核验工作状态。活跃/待机可设置语音或视听唤醒；弱网下降低视频帧率和码率以维护语音链路。单连接上限当前 60 分钟，若服务端返回更短上限从其规定。

## 后台委派与价格

官方指南支持通过 Pi 或 JavaScript 自定义执行器接异步任务，执行接口与实时语音会话独立，详见 SDK 归档；这不是 Mossdive 的桌面内部实现。官方 API 模型页列语音活跃 0.25 元/分钟，视听活跃 0.40 元/分钟，语音待机 0.05 元/分钟、视听待机 0.08 元/分钟；联网搜索成功调用 0.02 元/次。按实际各状态结算；连接前预占 0.75 元用于余额核验，非最低消费。价目不是 MosMos beta 的收费政策，且可变化。

- [Mossdive](../../wiki/entities/mossdive.md)
- [MOSS-Live 早期官方归档](openmoss-moss-live.md)

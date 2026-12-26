# VBOT VPP Studio：Skydive 四足机器人网页驾驶舱

- **类型：** repo
- **入库日期：** 2026-12-26
- **项目页：** https://www.vbot.cn/Detail
- **代码：** https://github.com/VitaDynamics/vbot-vpp-studio
- **核对范围：** 固定提交 e9496e0a4776c83dceb58b0446c61b538fd45580 README 全文、中文 Skydive 驾驶舱教程 217 行全文、LICENSE、device/main.py、controller.py、perception.py、web/app.js 和测试文件。官方产品页与官方视频入口（未独立播放）。
- **通读：** 已完成
- **知识页：** [独立详情节点](../../wiki/entities/vbot-vpp-studio.md)

## 原文核对与证据

官方 [教程](https://github.com/VitaDynamics/vbot-vpp-studio/blob/e9496e0a4776c83dceb58b0446c61b538fd45580/docs/tutorials/skydive-teleop-cockpit.zh-CN.md)，[官方演示视频](https://www.youtube.com/watch?v=147TTlukuc8)。24 KB 指示例包大小而非模型或全 Studio；30 fps H.265 fMP4/MSE，降级 JPEG 1 Hz；SSE 状态每 250 ms。代码 main.py api_move → CockpitController.execute_move → robot.teleop.session/move_for，向前运动分片 220 ms，每片判断 BEV/深度 clearance。clearance 为 None 时该前向条件不拦截；实例头仅在提供且不匹配时 409，因此不等于身份认证或安全认证。Apache-2.0，仿真和硬件授权分别核对；MAX 只能通过手机 App 安装，DEV/EDU 有设备 CLI。未运行实机或仿真测试。

## 对 wiki 的映射

- [独立项目页](../../wiki/entities/vbot-vpp-studio.md)：维他动力在 VPP 开发工坊内提供可仿真和真机接入的 Skydive 驾驶舱，通过机载感知、受限离散操作和本地控制执行任务。

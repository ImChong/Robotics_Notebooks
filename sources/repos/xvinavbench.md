# XVINavBench 官方 SDK 源码

- **类型：** repo
- **原始仓库：** https://github.com/xvirobotics/xvinavbench
- **固定提交：** https://github.com/xvirobotics/xvinavbench/tree/4569ce34ef6676620138724b7935281272e350ab
- **许可：** LicenseRef-Apache-2.0-No-Claude-1.0（非标准 Apache 2.0；对特定组织及为其利益使用有限制；独立第三方非该组织目的另行规定）
- **核对日期：** 2026-12-26
- **映射：** [XVINavBench](../../wiki/entities/xvinavbench.md)

实际阅读官方 README、ACTIONS、LICENSE、policy.py、tests/test_actions.py、tests/test_policy_rounds.py，取得两wheel并解压检查ZIP目录和源码。client 20,557 B Git blob 4337d8d1e602a3f224b847fbf6caa03abf18b18e；server 270,066 B Git blob ece2f74d503921f745b4e8a5489ee150862a8437；两包均与官方tree SHA一致、ZIP CRC检查无错。仅归档独立技术总结，不转载源码。

server public_command 只授权 primitive/path，拒绝私有poses/planner、continuous；内部旧evaluation/protocol.py仍描述pose profile和task macro指标，当前榜单以网页文档和当前public boundary、region_units v3为准。local400 engine配置为异步、unpaced、CPU physics、10Hz simulation RGB、每action1000 ticks含准备与land，最多200 ticks保留刹停；实际episode上限按版本绑定，旧默认3万/附加1.5万/最高9万与当前公开Prime 250000应急上限不可混同。policy_watchdog追踪推理ID，纯头部与导航分预算；执行而非发包才消耗决策。ordered_goals只匹配活动阶段，测量控制采样去重，最后须STOP且在final region；region_units v3失败至多possible−1，缺失/基础设施错误不计units，完整评分要求完整cohort。FrontRGBObserver内部可有pose/depth，不表示公开RGB track暴露真值。官方轮次测试用mock或理想运动检查，不是真机或者本次运行结果。未安装wheel、调用服务或执行评测；需本地环境与资产、托管凭证另行申请。

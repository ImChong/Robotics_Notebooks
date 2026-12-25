# RevoHuman — BrainCo 产品与采集系统

- **原文：** <https://braincotech.github.io/brainco-revohuman-sdk/revohuman/>
- **机构：** 强脑科技（BrainCo）
- **代码：** <https://github.com/BrainCoTech/brainco-revohuman-sdk>
- **论文与报告：** <https://braincotech.github.io/brainco-revohuman-sdk/techreport/#report>
- **通读：** 已完成
- **核对范围：** 官网产品页全正文，包括 P1/PTV1/PTVE1 对照表、设备结构、采集与数据出口和演示说明；与官方 SDK README、参考手册、示例区分产品能力和开发接口。未联系销售、购买或测试硬件。
- **核验日期：** 2026-12-25

## 产品规格与能力

P1：每手 21 编码器，额定 ±0.5°、200 Hz，6DoF 腕追踪，单手套标称 160.85 g，5 V 有线 USB；不含触觉/腕相机。PTV1：另加 241 taxels/手，约 215 Hz、标称 0–20 N、0.01 N 读数分辨率，VGA 30 fps rolling shutter，D/H/V 172/136/108°，单手套 288.10 g。PTVE1：再加头部双目 1920×1200 每眼 30 fps global shutter，H/V 190/120°，头部 6DoF、350 g、5500 mAh，基站、500 g 采集 PC（不含另列可换电源）；本地 MCAP 导出或云上传。三款手套外形均标称 178.3×145.8×117 mm。

报告三跟踪器 125 Hz 与 P1 SDK 手册腕跟踪器约 250 Hz 属不同采集配置；不要硬拼成统一频率。产品页展示四个 3D 人类录制片段，不是机器人自主策略。

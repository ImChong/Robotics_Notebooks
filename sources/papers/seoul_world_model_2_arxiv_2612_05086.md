# Seoul World Model 2: Agentic Simulation of a Real City from Ground to Sky

- **类型：** arXiv v1 预印本
- **原文：** [arXiv:2612.05086v1](https://arxiv.org/abs/2612.05086v1) · [HTML](https://arxiv.org/html/2612.05086v1) · [PDF](https://arxiv.org/pdf/2612.05086v1)
- **官方项目页：** [seoul-world-model-2](https://seoul-world-model-2.github.io/) · [项目归档](../sites/seoul-world-model-2.md)
- **作者：** Geon Yeong Park、Gayoung Lee、Jungho Lee、Minhyeok Heo、Minkyung Kwon、Hyunwook Choi、Junho Kim、Jong Chul Ye、Sujung Kim、Jin-Hwa Kim
- **机构：** KAIST AI、NAVER AI Lab、NAVER LABS、首尔大学 AIIS
- **版本日期：** 2026-12-03
- **核对范围：** 34 页：正文 §§1–5、表 2–4、附录 A–H（地理资料、数据、模型、评测协议与局限）
- **通读：** 已完成

## 版本与方法事实

1. 解析地点、事件参数和可接受的视角，从全景图、地形标高、建筑轮廓等检索证据；共享 SceneState 记录假设和推导。
2. 根据事件尺度规划镜头和距离，把影响区域投影到检索视图、局部编辑成多阶段草图，并生成与草图一致的 caption；验证可回退重做。
3. 用几何条件插值扩增稀疏航拍图；统一地面与航拍相机位移的尺度，视频模型按轨迹与对齐参考自回归生成。

## 评测与许可

| 证据 | 作者报告 | 使用条件 |
| --- | --- | --- |
| 论文表 2：街面 FVD（TF） | 511.80 → 372.15（降低 27.3%），Busan 与 Ann Arbor 的平均 | 不是导航成功率；街面相机误差在该设置略退步 |
| 论文表 2：空中相机误差（TF） | 0.2504 → 0.0853（降低 65.9%） | 同 TF 设置，非地图的米制误差 |
| 论文图 6 / 附录 E：66 个城市事件 | 31.8% → 83.3%，从 SWM1 仅文字到 SWM2 草稿加描述 | 按视频事件表现、周边保真和运动等评估，不代表真实灾害预测 |

论文为 CC BY-NC-SA 4.0；不得据此推断模型或地理数据的许可。

## 对 wiki 的映射

- [Seoul World Model 2：从街面到空中的真实城市视频推演](../../wiki/entities/paper-seoul-world-model-2.md)

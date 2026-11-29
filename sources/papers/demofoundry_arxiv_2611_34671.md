# DemoFoundry: Toward Scalable Photorealistic Robot Data with Coding Agents and Generative Rendering

- **作者：** Ruixiang Wang、Xinyue Yao、Xuanning Zhou、Yueci Deng、Yongyi Su、Kui Jia
- **机构：** 香港中文大学（深圳）、跨维智能（DexForce Technology Co., Ltd.）、佛山大学（Foshan University）
- **版本：** arXiv:2611.34671v1，2026-11-25
- **原文：** [摘要](https://arxiv.org/abs/2611.34671) · [HTML](https://arxiv.org/html/2611.34671v1) · [PDF](https://arxiv.org/pdf/2611.34671v1)
- **项目：** [项目主页](../sites/demofoundry-project.md) · [源码](../repos/demofoundry.md) · [公开数据](../datasets/demofoundry-real-proxy.md)
- **核对范围：** v1 正文 §1–5、图 1–7、算法 1、表 1–4、附录 A–E；复核发布的视频配对口径及源码入口，未训练模型或执行真机评测。
- **通读：** 已完成

- §3.2：从 DROID、AgiBot World、RoboMIND、RH20T 构造已对齐的真实视频和代理重放，论文统计 1,884 对、1,522.03 分钟（按相机汇总）；用代理视频和实拍首帧作条件、实拍视频作监督，适配 LTX-2.5 与 MiniMax-H3。该统计与已公开仓库文件数分别记账。
- §3.3：新场景需要参考影像、机器人说明和相机标定；可执行程序用布局查询、抓取、逆运动学等工具生成并检查仿真轨迹。动作与状态来自动力学执行，之后只替换渲染观测。
- 表 2–4：H3 配对适配后 FVD 808.74→258.81、事件对齐（±0.5 秒）80.95%→95.23%；Marvin M6S 三任务、每任务每条件 30 次真机试验，50 条纯生成示范每任务时 π0.5 均值 60.0%，纯仿真 27.8%，50 条真机示范 62.2%。
- §4.4–4.5：数据缩放与成本都是特定任务/设置；成本按已训练的渲染器摊销，未计重新训练成本。外观对照的三个变化在训练覆盖内，并非未见任务。
- §5：多相机生成的一致性和自回归长片漂移仍是限制。

- **对应知识页：** [DemoFoundry](../../wiki/entities/paper-demofoundry-photorealistic-robot-data.md)

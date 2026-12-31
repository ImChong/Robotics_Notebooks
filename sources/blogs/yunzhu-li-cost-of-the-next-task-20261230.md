# Yunzhu Li — The Cost of the Next Task

- **类型：** 研究者年终观点文章（不是论文）
- **作者：** Yunzhu Li（@YunzhuLiYZ）
- **发布日期：** 2026-12-30 18:40:14 UTC（北京时间 12 月 31 日）
- **作者原帖：** <https://x.com/YunzhuLiYZ/status/2138344428666499232>
- **全文：** <https://x.com/i/article/2138314391401676801>
- **读取副本：** <https://api.fxtwitter.com/YunzhuLiYZ/status/2138344428666499232>（公开 API 镜像，返回原帖及同一 article ID 的富文本）
- **核对日期：** 2026-12-31
- **核对范围：** 读取作者原帖和 API article.content 的 77 个有序正文块（标题、各小节、图注、注释、超链接实体表）；未播放全部嵌入视频或逐篇通读所有被引论文，不能独立认定外部案例已复测。
- **通读：** 已完成
- **代码与数据：** 观点文章本身没有附统一算法实现、评测数据或训练权重；所引项目各自独立。
- **映射：** [下一项任务的成本](../../wiki/entities/article-yunzhu-li-cost-of-next-task.md)

## 作者论证

- 常见研究固定示范数，比较成功率；真实应用应固定下一项新任务的需求（质量、节拍、无接管和预算），反向测达到该阈值的时间与人力。说明性工位目标是 99.5% 合格装配、达到人工吞吐，并把失败、重试、停机计入整班产出。
- VLA/WAM+DAgger：数据量和状态分布不是同一件事。若错误以每 200 件一次发生，在独立且稳定概率的理想假设下收集十次需期待约 2,000 件。纯专家示范可能错过恢复状态。
- Agentic robotics：可先主动识别未知接口，再写程序或闭环推理。作者以 Pixel Code Policy 的 50 条示范、CPU <19 ms/次、13 ALOHA 任务选中程序平均生成 3.8 h/1.12 亿 token 为例。运行时低延迟和开发期成本要分别测量，不把这些数字视为通用生产基准。
- Real2Sim2Real：把稀有失败附近设为仿真重置起点，再改变接触初态主动寻找反例。关键是失败机理在仿真和真机同源；两个参数都能拟合同一轨迹时，主动选择能区分两者的受控实验。吞吐要求变化可改变所需物性保真度。
- 前沿模型能降低研发门槛，但作者认为机器人真实运行数据、失败分布、纠错能力及工程知识仍是不可替代的资产。此为观点，不是关于产业归宿的确定结论。

## 相关一手入口（作者文章所引）

- [DAgger 原论文](https://proceedings.mlr.press/v15/ross11a.html)
- [Code as Policies](https://code-as-policies.github.io/) ｜ [VoxPoser](https://voxposer.github.io/) ｜ [ReKep](https://rekep-robot.github.io/)
- [Pixel Code Policy](https://jianghanxiao.github.io/pixel-code-policy/)（文章注明开发成本；本次没有重新审计该实验）
- [GEN-1.5](https://generalistai.com/blog/gen-1.5) ｜ [GEN-1](https://generalistai.com/blog/gen-1) ｜ [π1](https://www.pi.website/blog/pi1)
- [World Labs：Real-to-Sim-to-Real](https://worldlabs.ai/blog/real-to-sim-to-real) ｜ [LQR-Trees](https://groups.csail.mit.edu/robotics-center/public_papers/Tedrake09a.pdf)
- [相关 time-to-threshold 研究索引](https://proceedings.mlr.press/v164/johns22a.html)


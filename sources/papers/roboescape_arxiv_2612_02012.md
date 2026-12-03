# RoboEscape 论文归档 | RoboEscape Paper

- **作者：** Kaining Ying、Lihong Lin、Haonan Han、Zhiquan Wu、Junyan He、Chen Xin、Guanglu Wan、Jie Hu、Henghui Ding
- **机构：** 复旦大学、清华大学、美团
- **版本：** arXiv:2612.02012v1，2026-12-01 提交。
- **全文：** [摘要](https://arxiv.org/abs/2612.02012v1) · [HTML](https://arxiv.org/html/2612.02012v1) · [PDF](https://arxiv.org/pdf/2612.02012v1)
- **核对范围：** 正文 §1–6 与补充 §7–11，区分生成准入验证、模型评测协议、尝试覆盖、物理失败与工作区记忆。
- **通读：** 已完成
- **关联归档：** [官方站点](../sites/roboescape.md) · [官方代码](../repos/fudancvl_roboescape.md)

## 证据索引

- §3、图 2：机关按前提与效果组合，先过符号、场景容量及线索筛选，再在物理仿真执行参考计划；5 mm 接触穿透和 2 mm 抓持/静置接触视觉间隙属于准入口径。
- §4：评测时动作保护阈值为 2 mm 监测穿透，和关卡准入阈值不是同一条件；终态进度按剩余参考路径计算。
- §5、表 3、§10：560 次尝试来自 Basic 220 次、四个全套配置在多房间 320 次，以及额外 Easy 20 次。多房间 15/80 对 13/80，配对 McNemar 双侧 p = 0.791。
- §6、§11：单一仿真平台及一次尝试限制结论；工作区观察历史和脚本重用的个案不能建立因果效果。

- **Wiki：** [RoboEscape](../../wiki/entities/paper-roboescape.md)

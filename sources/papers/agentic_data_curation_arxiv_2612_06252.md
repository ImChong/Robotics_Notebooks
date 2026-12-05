# Agentic Data Curation: Coding Agents Can Train Policies to Privileged-Code Success Rates

- **来源：** [arXiv v1](https://arxiv.org/abs/2612.06252v1) · [PDF](https://arxiv.org/pdf/2612.06252v1) · [作者项目页](https://xinyuezhu.com/agentic-data-curation/)
- **作者：** Xinyue Zhu、Shuangyu Xie、Kaiyuan Chen、Uksang Yoo、Yuke Zhu、Linxi Fan、Spencer Huang、Ken Goldberg
- **机构：** 加州大学伯克利分校（UC Berkeley）、英伟达（NVIDIA）
- **版本：** 2026-12-03 提交，PDF 16 页；SHA-256 `81073a8887bca635c8f9137e4ed58f41e59b99dfc1d4c3d1b52763f567b8ed37`。
- **核对范围：** §1–7 和附录 A–D，特别是 Fig. 2 对照、方法 §3、表 2–4 结果、§5 失效案例及表 5–9 的预算和改动口径。
- **通读：** 已完成

- Fig. 2 在相同学生训练流程下比较不同特权教师生成的数据，教师至少 97%，学生约 10–69%；教师成功不说明演示对学生可辨识、策略一致或包含恢复覆盖。
- §3：在开发场景对失败 rollout 与脚本节点做对齐，联合调整脚本、数据及允许的训练设置。留出评测每个单任务最多提交 3 次、每个多任务套件 5 次；反馈用于选择结果，不是完全不参与选择的额外测试集。
- 表 2：11 个单任务中，初始教师均值 99.1%、初版脚本训练的学生 31.4%、最终学生 98.0%；34.5% 是混合比较列，两个无公开基准演示的任务用初版学生填入。单任务学生评估 200 场景，教师评估 500；两个多任务套件每任务 50 回合。
- 表 3：LIBERO-Long SmolVLA（10 项）33.4%→93.6%，RoboTwin 2.0 π0.5（5 项）82.8%→96.8%，箭头均为初版脚本数据到最终数据。
- 表 4：用双臂实景数字孪生及随机化训练 ACT；无真机演示或微调，真机插盘 20/20、将胶带放入抽屉 19/20。不是多数仿真基准已完成部署。
- 限制：固定任务分布，每任务改进只运行一次；数据与训练／执行参数可同时变化，不能把总增益全部归因于一个因素。表 9 的成本是模型 API，不含仿真与训练 GPU。
- [代码、数据与权重归档](../repos/agentic-data-curation.md)。

# SeeingTouch: Grounding Touch in Vision for Contact-Rich Manipulation

- **类型：** paper
- **论文：** [摘要](https://arxiv.org/abs/2612.06044v1) · [PDF](https://arxiv.org/pdf/2612.06044v1) · [HTML](https://arxiv.org/html/2612.06044v1)
- **版本：** v1，2026-12-03。
- **机构：** 普渡大学、德克萨斯农工大学、佐治亚大学。
- **项目页：** <https://seeingtouch.github.io/>
- **代码：** <https://github.com/ZhangZhiyuanZhang/SeeingTouch>
- **核对范围：** v1 正文 §I–VI，式 1–5，图 2–7、表 I–V、物理与数字显示控制和跨传感器实验。
- **通读：** 已完成
- **对应节点：** [SeeingTouch：将触觉显示在视野内的接触丰富操作](../../wiki/entities/paper-seeingtouch.md)

SeeingTouch 把触觉传感器信号转换为统一接触图，并用夹爪上的 RGB LED 显示给摄像头，以视觉策略执行接触丰富操作。

作者提供 [数据](https://huggingface.co/datasets/ZhiyuanZhangZhiyuan/SeeingTouch) 和 [检查点](https://huggingface.co/ZhiyuanZhangZhiyuan/SeeingTouch-Models)。官方 README 提供 seeingtouch 的 prepare、evaluate、benchmark 与训练入口；已静态阅读 [LeRobot 适配器](https://github.com/ZhangZhiyuanZhang/SeeingTouch/blob/7161242cceaec2672e1390f994a5b006be41256a/src/seeingtouch/inference/lerobot_adapter.py) 和 [运行时](https://github.com/ZhangZhiyuanZhang/SeeingTouch/blob/7161242cceaec2672e1390f994a5b006be41256a/src/seeingtouch/inference/runtime.py)，未下载权重执行。

- **2026-12-09 补核：** §IV 每方法每主表任务 20 次，表 II 齿轮装配为 Vision 40%、SeeingTouch 75%、SeeingTouch-WAM 85%。表 I 只计齿轮检查点的模型块推理时间，不能推断相机与物理显示链路总时延。

[官方项目归档](../sites/seeingtouch.md)

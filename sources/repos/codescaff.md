# CodeScaff 公开实现与推物示例

- **代码：** [固定提交 6285d8e](https://github.com/123qwedsa123/CodeScaff/tree/6285d8e3ac2f109185ea3438a999097ecb2e3a1a) · [Apache-2.0](https://github.com/123qwedsa123/CodeScaff/blob/6285d8e3ac2f109185ea3438a999097ecb2e3a1a/LICENSE)。
- **核对范围：** README、[三自由度推物示例入口](https://github.com/123qwedsa123/CodeScaff/blob/6285d8e3ac2f109185ea3438a999097ecb2e3a1a/examples/reach_push_arm/run_end_to_end.py#L89-L369)、训练和蒸馏调用。
- **发布边界：** 提供独立推物示例和 RobotProfile 接入模板。论文机器人模型、标定和驱动不随仓发布。仅静态核对，未运行。

示例从程序采集开始，依次训练状态教师、生成视觉示范、训练 BC、进行 DAgger，最后写入独立闭环评测。若教师在训练初态的成功率低于 25%，可进入脚手架辅助回退分支。

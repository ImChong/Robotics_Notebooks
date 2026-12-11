# roto：全片段轨迹优化重定向

- **代码：** <https://github.com/qiayuanl/roto>
- **固定版本：** <https://github.com/qiayuanl/roto/tree/1f715f3891b9ca5178818079d50aa68139ea9634>
- **核对范围：** README、CLI 文档、输入/求解/质量验收路径（cli.py、retarget/clip.py、retarget/problem.py、retarget/solver.py）和许可；静态核对，未运行 MuJoCo。
- **通读：** 已完成

代码为 Apache-2.0；机器人资产和输入数据另查各自许可。

源码锚点：[CLI](https://github.com/qiayuanl/roto/blob/1f715f3891b9ca5178818079d50aa68139ea9634/src/roto/cli.py#L278-L284)、[整段求解与保存](https://github.com/qiayuanl/roto/blob/1f715f3891b9ca5178818079d50aa68139ea9634/src/roto/retarget/clip.py#L97-L120)、[SQP 循环](https://github.com/qiayuanl/roto/blob/1f715f3891b9ca5178818079d50aa68139ea9634/src/roto/retarget/solver.py#L654-L692)、[画廊口径](https://github.com/qiayuanl/roto/blob/1f715f3891b9ca5178818079d50aa68139ea9634/docs/gallery.md)。

## 对 wiki 的映射

- [独立项目详情](../../wiki/entities/roto-motion-retargeting.md)

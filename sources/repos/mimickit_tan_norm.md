# Source: MimicKit `tan_norm` 旋转观测编码（xbpeng/MimicKit）

- **Title**: MimicKit `quat_to_tan_norm` / `tan_norm_to_quat` 实现
- **URL**: https://github.com/xbpeng/MimicKit/blob/a2c41528c2a34b638611f6c618e4a59f0e151179/mimickit/util/torch_util.py
- **相关调用**: https://github.com/xbpeng/MimicKit/blob/a2c41528c2a34b638611f6c618e4a59f0e151179/mimickit/envs/char_env.py (`compute_char_obs`)
- **Author**: Xue Bin Peng 团队
- **Year**: 2025（MimicKit 仓库；函数沿 Isaac Gym / 运动模仿栈惯例）
- **Type**: Code / API 摘录
- **License**: Apache-2.0
- **通读：** 已完成
- **核对范围：** 固定 MimicKit `a2c41528c2a34b638611f6c618e4a59f0e151179` 的编码/解码三个完整函数、`compute_char_obs` 与 `compute_tar_obs`、SMP 读回调用点，以及 ProtoMotions 官方在线源码内两支转换。此项不表示通读两个项目或实机验证。
- **入库日期**: 2026-09-09
- **一句话说明**: 将 SO(3) 四元数编码为 6 维 `tan_norm`（旋转后的参考切向 + 法向），作为 DeepMimic / AMP 等环境的 `root_rot_obs` 与 `joint_rot_obs`，避免四元数 $q \equiv -q$ 双覆盖。

## 开源状态（步骤 2.5）

- **已开源**：MimicKit 主仓 `xbpeng/MimicKit`，Apache-2.0；观测编码在 `mimickit/util/torch_util.py` 与 `mimickit/envs/char_env.py` 可直接核对。
- **姊妹实现**：NVlabs [ProtoMotions](https://github.com/NVlabs/ProtoMotions) 的 `protomotions/utils/rotations.py` 提供同名 `quat_to_tan_norm` / `tan_norm_to_quat`（接口与语义对齐 MimicKit）。

## 固定实现与边界

- MimicKit [torch_util.py L221–239](https://github.com/xbpeng/MimicKit/blob/a2c41528c2a34b638611f6c618e4a59f0e151179/mimickit/util/torch_util.py#L221-L239)：按任意批维构造两个参考轴，旋转后 reshape；逆变换直接用叉积补 y 轴并按列堆叠，然后转四元数。没有独立的重正交步骤。
- MimicKit [char_env.py L398–430](https://github.com/xbpeng/MimicKit/blob/a2c41528c2a34b638611f6c618e4a59f0e151179/mimickit/envs/char_env.py#L398-L430) 和 [deepmimic_env.py L614–665](https://github.com/xbpeng/MimicKit/blob/a2c41528c2a34b638611f6c618e4a59f0e151179/mimickit/envs/deepmimic_env.py#L614-L665)：分别对当前状态和参考帧处理相同旋转编码；源代码中的根航向分支不改变局部关节四元数的处理方式。
- [ProtoMotions 官方在线源码](https://nvlabs.github.io/ProtoMotions/_modules/protomotions/utils/rotations.html)：同样编码 x、z；逆变换对输入与叉积归一化后，以 x、y 叉积再建 z。四元数标量位置通过 `w_last` 传入，不应把两库默认布局泛化为同一约定。
- SMP 数据集的读回接口解码 `root_rot_obs` 与 `joint_rot_obs`；它不是上述策略观测编码的必要阶段。

## 对 wiki 的映射

- [tan_norm 旋转观测表示](../../wiki/formalizations/tan-norm-rotation.md)：用于区分该编码与 Zhou 6D，并解释观测路径和近共线输出的边界。

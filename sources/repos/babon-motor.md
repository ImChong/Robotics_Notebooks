# MOTOR 官方实现与 444 肌肉商业许可版本

- **代码：** https://github.com/Babon-Innovations-b-v/motor
- **固定源码：** bb9b7a1f8389803c0aa3f511fb0c00779a3dba58（2026-12-22）
- **正式文稿：** [working draft（2026-11-18，旧 416）](../papers/motor-babon-working-draft-2026-11-18.md)
- **核对范围：** README，NOTICE 许可相关条目，pyproject.toml，motor/run/__init__.py 输入输出/入口，motor/myo、motor/commercial 模型组合源码及其测试，motor/solvers 源码与测试，以及模型 XML actuator 元素、2026-12-10 实验记录全文；未完整执行 MuJoCo/模型编译及全部代码、GPU 验证或下载原始实验视频。
- **通读：** 已完成

## 固定版本核查

- [run](https://github.com/Babon-Innovations-b-v/motor/blob/bb9b7a1f8389803c0aa3f511fb0c00779a3dba58/motor/run/__init__.py) 读取 job.json（rate、gravity、模型、每人 kg/height、SOMA 27-joint rig、world 矩阵及低模 skin/ground triangles、residual 和 adjust 限值），在 Newton 建成的 MuJoCo 模型上做拟合、RRA、静态优化；GPU MuJoCo Warp，CPU 逐帧回退。可选 motor=dynamics/muscles whole-trial solve（不是旧草稿主要评测）。写 out.json/out.npz，每帧 angles、torques、GRF、contacts/COP、activations、forces、residual、reserve、bone pose 和 muscle paths。
- [myo](https://github.com/Babon-Innovations-b-v/motor/blob/bb9b7a1f8389803c0aa3f511fb0c00779a3dba58/motor/myo/__init__.py) 按 SOMA 身材和质量缩放骨组、肌腱长范围，但峰值等长肌力未按个体缩放；仅 commercial body 类型可用。 [commercial](https://github.com/Babon-Innovations-b-v/motor/blob/bb9b7a1f8389803c0aa3f511fb0c00779a3dba58/motor/commercial/__init__.py) 将 MoBL-ARMS 非商用臂/手换成 Seth 2019 肩臂＋Holzbaur 2005 肘肌＋Lee 2015 手，并镜像到两侧；12/22 清除仓内旧臂/手资产。
- **本次独立静态核算 444**：Python XML 解析 vendored 主模型 includes 下 actuator 标签（非 default）：myotorso_assets.xml 210、myolegs_muscle.xml 80；seth2019_shoulder.xml 单侧 77，源码双侧附加；其他主 include actuator 0。因此 210+80+2×77=444，符合 README。未编译最终模型，故此是固定版本 XML/组合源码静态计数，不是整个人体的真实解剖肌肉枚数或实测力。
- **本次运行 4/4 官方 CPU 数学用例**：隔离加载 [solvers](https://github.com/Babon-Innovations-b-v/motor/blob/bb9b7a1f8389803c0aa3f511fb0c00779a3dba58/motor/solvers/__init__.py) 及 test_each_solver_meets_a_hand_worked_answer.py 内 CHECKS，numpy/scipy 后端，bounded least squares、ADMM ball constraint、低通、差分四组返回空失败列表。未执行 motor.run 或 Blender/Pose 网络。
- [pyproject.toml](https://github.com/Babon-Innovations-b-v/motor/blob/bb9b7a1f8389803c0aa3f511fb0c00779a3dba58/pyproject.toml) Python3.12；**README 仍列旧 Newton 1.7/MuJoCo 3.15/Warp 1.18；固定源码实际 pin 是 Newton git 4430544f8a334879c1e601f16d57ffceda64bc8b、MuJoCo 4.0.1、vendored MuJoCo Warp 4.0.1、Warp 1.19.0。** 复现以 uv.lock/pyproject 为准，不能把 README 历史组合当最新。

## 2026-12-10 商用体实验与旧草稿分开

[作者实验记录](https://github.com/Babon-Innovations-b-v/motor/blob/bb9b7a1f8389803c0aa3f511fb0c00779a3dba58/paper/motor/evidence/commercial-labval-2026-12-10.txt)：MOTOR 018e37d，9 人，717/719 scored（2 solver error）；每 camera 单独运行。与旧体比较时 GEM-X 输入于 12/04 重估且拟合有变化，不是只换身体的受控消融，旧版实验室替换输入的 159 trial 在新体未重跑。

| 指标 | 12/10 commercial | 11/7–9 former | 对照 OpenCap |
|---|---:|---:|---:|
| 45° 非跳落 15 角 MAE (deg) | 6.11 | 5.6 | 4.8 单目 |
| Cam1+3 四活动等权双脚竖向 GRF MAE (%BW) | 15.32 | 13.3 | 11.4 双目 |
| 同口径 15 joint moments MAE (%BW×height) | 2.27 | 2.17 | 1.22 双目 |
| 全五相机 pooled 16 EMG channels mean r | 0.273 | 0.23 | — |
| L4 solver median s/recording | 94.3（669 runs） | 66.214（715 runs） | 硬件/口径不同 |

新版另报 H100 PCIe 68.7 秒 median（48 runs，0.879 秒/帧），与旧 L4 结果非配对速度试验；输入估计不计入 solver 时间。肌力估计仍缺个体肌力校准及直接 ground truth，EMG 相关弱。

## 许可证

[LICENSE](https://github.com/Babon-Innovations-b-v/motor/blob/bb9b7a1f8389803c0aa3f511fb0c00779a3dba58/LICENSE) MOTOR 自身 MIT。[NOTICE](https://github.com/Babon-Innovations-b-v/motor/blob/bb9b7a1f8389803c0aa3f511fb0c00779a3dba58/NOTICE)：MuscleMimic Models、MyoSuite/myo_sim Apache-2.0；Seth 肩臂 CC BY 4.0；Holzbaur 肘肌 BSD-3-Clause；Lee 手 MIT，保留署名/原许可证。12/22 前的历史提交仍含 MoBL-ARMS 非商业材料，不应跨版本照抄资产授权。OpenCap LabValidation 原始数据按 Apache-2.0 获取、作者未重新分发。这里不复制原资产。

## Wiki

- [MOTOR](../../wiki/entities/paper-motor-babon.md)
- [BREATH](../../wiki/entities/project-breath.md)

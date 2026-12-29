# InterHarness G1 + Revo2 公布数据与回放入口

- **原文：** [数据集](https://huggingface.co/datasets/yufeizhu/InterHarness) · [固定 revision](https://huggingface.co/datasets/yufeizhu/InterHarness/tree/2b19052d032086a9a35b487ee43868ed4da50953) · [README](https://huggingface.co/datasets/yufeizhu/InterHarness/blob/2b19052d032086a9a35b487ee43868ed4da50953/README.md) · [play.py](https://huggingface.co/datasets/yufeizhu/InterHarness/blob/2b19052d032086a9a35b487ee43868ed4da50953/play.py)
- **类型：** 公开（非 gated）运动学轨迹数据、机器人模型与回放源码；非完整合成实现
- **核对日期：** 2026-12-29；HF revision 2b19052d032086a9a35b487ee43868ed4da50953（lastModified 2026-12-22）
- **核对范围：** README、229 行 play.py 全文、index.csv 与 sets.csv 全表、HF API 递归文件清单（无后续分页），实际读取一个公开 NPZ 三段轨迹。未下载完整资产/全部数据、未跑 MuJoCo viewer 或策略。
- **通读：** 已完成

## 发布覆盖及独立清点

README 表格与 CSV 独立清点一致：184 sets / 8717 runs / 57.9369 小时（四舍五入 57.9）；全部 50 FPS。GRAB 4845、OMOMO 1985、BEHAVE 1887；train 8309 / val 408；2502 左手镜像与原轨迹的 split 全部一致。左右/双手/足标签 3555/2879/2050/233。完整目录 267 文件、1,631,667,376 字节（包括对象网格、机器人资产等，不等于纯轨迹大小）。论文对象集 171 sets/8171 run/54.3h、总 G1 >70h；本版本 BEHAVE 扩增，未发布论文全部场景和 H2/SMPL-X 轨迹。

README 明示运动学数据，非整段动力学验证；持物为刚性随手移动、踢物用物理模拟。29 个身体关节、左右手各 11 个存储关节（Revo2 六驱动自由度含关节耦合），z-up、m、rad、wxyz 四元数；速度未存需差分。每条包含 root、body、hand、object、foot contact、phase、scene JSON；铰链物体另存两部分位姿及铰链角。50 FPS 是记录频率，不是实际机器人控制或论文统一评估器频率。

CSV 复算越界：1140/8717 条有越界，179 条 >0.01 rad，最大 0.2863 rad。手指耦合偏离 >0.02 rad 705 条，>0.1 rad 214 条，最大 0.2518 rad；不能将其直接视为驱动器指令。README 还列出小幅指垫离面、手指互触及部分任务数据少。NPZ 样本 `omomo/omomo_tripod_raise_onehand_v1.npz` 623825 bytes，HF LFS SHA256 1294693e158800ef627115fca7637a413148a697d76776567e888dec219a5f0e；含三 run（72 NPY 成员）共 3562 帧（1182、1189、1191）；NumPy 2.2.4 复核 LFS SHA256、body (T,29)、双手各 (T,11)、root pose、铰链顶部/头部 (T,3)、50 FPS 及关节有限值，均通过；root 四元数范数最大误差约 5.96e-8。

## 回放代码（不等于合成或控制）

`play.py --list <关键词>` 查 index.csv；`play.py <run>` 加载单文件对应前缀的轨迹，解析对象网格（支持 affine copy）及场景，从 G1/Revo2 MJCF 建 MjSpec，在 `Player.set_frame` 按关节名写 qpos、对象 mocap pose，调用 `mj_kinematics`，按 fps 循环显示或渲染关键帧/视频。对象和 fixtures 的碰撞掩码为 0，回放不调用动力学步进，也不解手指 equality coupling。AST 检查已通过；直接提取原 play.py 的 quat_mat 与 hits 两函数做 4 个 CPU 断言（单位四元数、90° 旋转、通过盒、避开盒），全部通过；完整 viewer 未执行。

许可证：README 的全数据及资产条款仍 TODO；机器人模型随文件提供 Unitree G1 BSD-3-Clause 与 BrainCo Revo2 Apache-2.0，原 GRAB/OMOMO/BEHAVE 对象网格各自条款仍须另查，不推出全数据商用授权。

映射：[InterHarness](../../wiki/entities/interharness.md)。

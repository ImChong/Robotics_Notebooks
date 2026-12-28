# project_superdex

- **标题：** Project SuperDex
- **类型：** repo
- **机构：** Meta Reality Labs Research / facebookresearch
- **链接：** https://github.com/facebookresearch/project_superdex
- **主页：** https://projectsuperdex.com/
- **最新发布：** [v1.2.0](https://github.com/facebookresearch/project_superdex/releases/tag/v1.2.0)（2026-12-18），固定 tag 提交 6ea0823f577a6e1186b16a82a4846f4b346bd6a3；stable 对齐发布。原归档 v1.0.0（2026-08-24），2026-09-09 首收录。
- **核对范围：** 2026-12-28 阅读固定 tag README、CHANGELOG 1.2.0 对应发布技术章节、SuperDex Lab/learning README、runtime 任务文件说明关键章节、release_labs.txt、release_recipes_test.py 与公开 controller/collector/trainer/eval 路径。实际用 Git 对象直接读取（大型完整 checkout 因磁盘不足未完成），验证 61 个 release labs 和 15 个任务目录，运行原始 5 项 release recipe 静态测试通过；未构建全量 C++、未训练策略/实机、未观看演示视频。
- **通读：** 已完成
- **开放：** Apache-2.0 第一方源码；资产与文档 CC-BY-4.0（例外按各自许可）；可选独立 `superdex_mesh_cli` GPLv3（实际 LICENSE），部分第三方资产/依赖限非商用、学术或其他条件。

## v1.2.0

- 六模块：Physics（接触优先、软体/薄壳/摩擦）、Robotics（机器人定义、控制器、传感器、执行器）、Recorder（Rerun 记录及恢复）、Studio（资产 authoring）、Lab（beta 强化学习）、Teleop（UE5 插件，Quest3 端侧实验）。
- Lab 新版 `.superdex_lab` JSON 描述 observation/action/reward/events/curriculum/terminations，任务与控制参数；`.superdex_learn` 可定义算法/运行选项。legacy Gymnasium 保留为 SuperDex Gym。CPU C++ Collector 采集、控制、DR、重置、inline MLP；Python RSL-RL PPO 更新，或 DAgger（scripted teacher）后 PPO；`--device cuda` 仅更新移 GPU。CleanRL/RLlib 适配器走同一 runtime。C++ `superdex_eval` 固定 episode 评价和 transfer actuator sweep，不表示真机验证。
- 61 个发布 labs（清单原始非注释行61、15不同任务目录；所有 .superdex_lab 跟踪文件151，不能混为61）。assets/release_recipes.json 共41条公开 recipe（36独立训练、5引用已有训练）；5/5 官方静态格式/映射测试通过。发布清单明确 expert policy 不随发；2x2 speed-cube student 需要七技能教师的自训权重。发布静态验证不是训练效果。
- 新机器人：Wuji Hand2.2、I2RT YAM、Dexmate DexS、Tianji PRO/M6、G1 render models、Allegro V5 刚性/软指尖。新增 controller JSON standalone superdex_control 在仿真和 ROS2 中复用（OSC_V3、JSC_V3、JointSpaceIkController），可选 jerk/碰撞约束，不保证未验证硬件效果。
- Physics 主 API 支持 shell actor；默认岛休眠，minRestTime 默认0.2s，静置后减少无效计算；新接触过滤规则需复查。发布说明作者报告不同场景性能约6–50%提升，部分约2×；依赖场景设置并非统一 benchmark。Recorder schema1.2 可记录移动静态 actor，多帧历史向后兼容但旧版不能读此类新 frame bank。Studio/Unreal 新增 shell/soft 部件与可视化、NIST Task Board 1；Web 嵌入及 replay source preview。
- 运行：`superdex-train --lab PATH [--learn PATH] --num_envs 256 --threads 16 --iterations 200 --log_dir runs/task`；导出 `model_<it>.pt/.json/.superdex_policy`，固定评估及 recorder；`pip install superdex-lab superdex-learning` 另需资产。Lab 是单精度 native，其他 Physics/Robotics 按默认 FP32、可安装 FP64 bindings。Python 标准 GIL CPython>=3.12（abi3）；Linux x86_64、Windows x86_64、macOS ARM，Lab macOS14+。UE5.5 Windows；Quest experimental UE5.8。

## 代码实现核对

`superdex.learning.entry.main` 设置 CUDA update 的 OMP_WAIT_POLICY 后导入 trainer.main；trainer 构造 sdl.Collector(lab,threads,seed...), EnvSpec/algorithm/Runner；common/run.py _start_window 将 policy（内存或文件）和 globals 交给 Collector.start_window，pop_event→Grid/WindowBuilder，algorithm.learn 更新、日志/评估/检查点；DAgger→PPO 的专家需自行生成。Eval C++ runtime/apps/superdex_eval.cpp 调 RunEval 输出 episode rows、summary、非有限值诊断。Runtime 文件继承/sections flatten 后合并，拒绝重复键；.learn 是受信任配置，因为可导入 Python class。临时只运行 release manifest 静态测试，未跑仿真器、控制器或训练。

## 对 wiki 的映射

- [Project SuperDex](../../wiki/entities/project-superdex.md)
- [Contact-Rich Manipulation](../../wiki/concepts/contact-rich-manipulation.md)
- [DexBench](../../wiki/entities/dexbench.md)

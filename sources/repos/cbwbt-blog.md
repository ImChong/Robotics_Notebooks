# CBWBT 公开实现、配置和验证记录

- **类型：** repo
- **URL：** <https://github.com/fxxie2/cbwbt_blog>
- **固定版本：** [94e310af0566c157805ee3ba2387d6d2121e8142](https://github.com/fxxie2/cbwbt_blog/tree/94e310af0566c157805ee3ba2387d6d2121e8142)
- **日期：** 2026-12-31
- **开源结论：** MIT 根 LICENSE；模型资产单独许可（X2 Mulan PSL v2，T2 BSD-3-Clause，跨本体逐模型 LICENSE）；随附 X2 SuperMimic 权重约 35.8 MB，因训练数据许可仅研究使用。LAFAN1、BONES-SEED 原始评测动作未随仓分发，自写示例动作公开。六个通用机器人配置随仓附带，其他八个要求 GMR 资产转换；不等于所有商用资源均可再分发。
- **核对范围：** 浅克隆固定 HEAD；根 README、单机/跨本体 README、X2 ROS2 README，通用 Controller/Planner、观测与参考加载、仿真评测、计分、C 求解入口及估计器关键分支、单机 Python 封装与 X2 Host 主要调用、上游测试和原始汇总。未逐行审阅所有 C 文件、未运行 ROS2 SDK/真机、未取得完整动捕测试集。
- **实际运行环境：** Linux x86_64、Python 3.12、MuJoCo 3.11.0、NumPy 2.6.0、SciPy 1.18.1；使用公开模型和示例。

## 运行入口

| 入口 | 核对 |
|---|---|
| code/cbwbt/compare.py 与 evaluate.py | X2 规则控制与独立训练的 SuperMimic；测试统一 simulator，计入计算延迟与约束 |
| code/controllers/x2/controller.py 与 plan.c / estimator.c | Python 通过 ctypes 调用编译的 C，前者 act 调用过滤器 f、规划 run，处理数值异常 |
| code_t2/controllers/t2/controller.py | 独立 T2 专用版；与 X2 并非同一冻结控制器 |
| code_cross/controller/controller.py | describe(model) 识别身体角色和长度质量，compiled 按自由度生成库；Controller.act 检查新鲜观测与命令历史，f 同化，Planner.act/run 求目标 |
| code_cross/tools/make_robot.py / make_all.py | 转换原厂 MJCF 和电机表；需资产合法许可，不是自动验证真机动力学 |
| code_cross/cbwbt/plant.py / motion.py / sensors.py / evaluate.py | 5 ms MuJoCo 步长、4 子步 50 Hz；参考按关节及 14 body 名称重排，流式读数，电机力矩-速度限幅与延迟队列，score.failed 与最终 done 分开 |
| code/robot/host.py、x2_node.py | X2 ROS2 软件入口、每 5 ms host.tick；track 每 4 tick 计算目标；默认不发布命令；丢传感器、倾斜、结束进入 damping。仿真消息测试非现场部署。 |

## 公开记录复算（不是重新运行作者完整数据）

- numbers/cross.json：每种条件 14×12 个格，每格整数 0–5；scaled 合计 833/840，x2_gains 834/840；四身体两设置各 237/240，G1 两设置各 59/60。校验格子与总和；修正前 800/840 属作者记录。
- numbers/data.json：核对 X2/T2 各类别 sim、again、hard 和 net 汇总，X2 76,974 次单核时间 p50 3.088 ms/p99 3.701 ms/max 4.792 ms，ROS 仿真消息 500 次典型 3.0 ms/max 6.6 ms；原始 JSON 见固定版本。
- 独立执行 X2 上游 tests/test_referee.py、test_official.py、test_hardware.py、test_robot.py：23 passed；覆盖公开示例与裁判、执行限制、扰动及无 ROS Host 行为，但并未重跑作者整套 LAFAN1/BONES-SEED。

- T2 专用版：原仓 code_t2/tests 全部 22 passed（test_real_robot.py 是模拟硬件误差与时钟的测试，并非实机）。
- 通用版：原仓 code_cross/tests 全部 7 passed，其中六个附带机器人配置各三个随机种子的自写 squat-and-turn 示例均完成（18/18），另一个测试核查 C 内核不出现专名；不是 14 身体 12 个原始动作的完整复现。

## 对 wiki 的映射

- [CBWBT](../../wiki/entities/cbwbt-heuristic-whole-body-tracking.md)
- [官方技术博客归档](../sites/cbwbt-project.md)

## 2027-01-01 发布快照复核

- [2f02b584](https://github.com/fxxie2/cbwbt_blog/commit/2f02b5846564d38eb3c8d71ca83a524c323ab2f4)（当前官方 HEAD，2027-01-01 05:22:18 UTC）为无父提交的重发快照，旧 SHA 的 raw JSON 仍可读取；不称作普通增量 commit。旧版运行测试仅对应 94e310af，不继承为新版验证。
- 读取新 README、三个实现 README、page.html/page_cross.html、生成后的 site/index.html/cross.html、numbers/data.json/cross.json，并检查新旧 13 个核心文件。通用版 controller.py、plan.c、estimator.c、evaluate.py、score.py 和跨本体 JSON 字节一致；X2 的 controller.py、estimator.c、plan.c 与 T2 的 controller.py、plan.c 有改动；X2 evaluate.py、score.py 未变。X2 新 controller.act 用 thread_time()+.014 作为截止，要求递增 step 与命令历史前缀一致，再调用 p.drive；T2 新 deadline=.0155。两者为专用控制器，不改变通用版 94 KB 的主体。
- numbers/data.json：六抽样各 draw 完成数加总与 done 一致。X2 LAFAN1 242/282（218/282）、日常531/552（526/552）、地面282/288（274/288）；SuperMimic 273/282（269/282）、539/552（539/552）、278/288（280/288）；T2 268/282（247/282）、441/492（416/492）、271/288（265/288）。专用杂技详见主节点。LAFAN1 X2 4.939° vs SuperMimic 9.526°，236 共同完成的 world_cm 28.157 vs 70.465。X2 78,927 步 CPU p50 1.497509 ms、p99 2.008981 ms、max 3.321568 ms，ROS 仿真消息 500 次典型2.0/max5.2 ms。
- numbers/cross.json 对 14×12 格整数重加，总数 833/840、留出237/240、G1 59/60，固定 X2 常数834/840；原跨本体记录保持不变。没有 129,514 全库 per-motion 日志。此次为静态与 JSON 复算，未重跑新版专用控制器、传感器或真实机器人。

# itwalks：小型舵机腿足机器人的智能体设计与步态搜索

- **类型：** repo
- **项目页：** https://abdumutalipabay0.github.io/itwalks/
- **代码：** https://github.com/abdumutalipabay0/itwalks
- **作者 / 维护：** GitHub 用户 abdumutalipabay0；独立开源项目，MIT（LICENSE）。
- **固定版本：** [59c70932b50e37ac60661b2d54231dcc36ed3adb](https://github.com/abdumutalipabay0/itwalks/tree/59c70932b50e37ac60661b2d54231dcc36ed3adb)，代码版本 0.2.0。
- **入库日期：** 2026-12-26（Issue [#5151](https://github.com/ImChong/Robotics_Notebooks/issues/5151)，作者建议收录）。
- **核对范围：** 官方项目页完整公开文字、README、SKILL.md、validation/README 与 EXAM.md 评测协议及变更日志、robot-json.md、walk-and-exam.md、sketch.md、print.md；脚本 itwalks.py 核对 CMA、Layout、train/practise/choose、evaluate、cmd_walk、controller、sketch 与机器人读取/输出入口；solid.py 核对几何库 API；69 项舵机参数表及 validation/results.json 24 条旧版本记录、known.json 状态和板级模拟测试入口。未通读每一份外部舵机数据表、未运行完整仿真、未播放全部画廊视频或测量真机。
- **通读：** 已完成
- **知识页：** [itwalks 独立详情节点](../../wiki/entities/itwalks.md)

## 原文与实现核对

- [SKILL.md](https://github.com/abdumutalipabay0/itwalks/blob/59c70932b50e37ac60661b2d54231dcc36ed3adb/skills/itwalks/SKILL.md)：编程智能体根据需求产生 robot.json/MJCF/URDF，check 核对质量和形态，walk 搜索与评测；零件设计由智能体负责。solid.py 生成舵机槽、测试件及网格，不保证实际打印配合。
- [itwalks.py](https://github.com/abdumutalipabay0/itwalks/blob/59c70932b50e37ac60661b2d54231dcc36ed3adb/skills/itwalks/scripts/itwalks.py)：CMA 类自己实现无梯度协方差搜索，Layout 可设镜像同步/交替或自由参数；每关节偏置、基频正余弦与二次谐波，可叠加最多六维 IMU 姿态/速率反馈，少于四足默认启用（可禁用，非所有双足案例都用 IMU）。控制周期 20 ms，评测普通物理步5 ms、精细物理1 ms。三轮候选由理想场景逐步加入扰动，选择使用另一个随机流的场景；初始搜索预算 10000（少于四足24000），按 gait×world rollout 计数而非梯度步，可多次重试，最终独立 exam。适应度 .6 平均+.4 最差及跌倒、过载、参数正则等惩罚。
- [EXAM.md](https://github.com/abdumutalipabay0/itwalks/blob/59c70932b50e37ac60661b2d54231dcc36ed3adb/validation/EXAM.md)：100场景10秒联合扰动（摩擦0.5–1.2、质量0.8–1.2倍、迟滞0/20/40ms、间隙、IMU噪声、初始偏差、外力等），另有起立/站立、停止重启、6mm起伏、热代理、40弱舵机场景、载荷与精细步长。90%不是实体成功概率；固定评测种子可能被 Agent 多轮选型间接利用，另种子复查结果更关键。弱舵机45–60%的40场景不改变主 verdict；热判据36%/50% 为 RMS扭矩相对标称堵转扭矩代理和外推，不是实测温度。
- [validation/README](https://github.com/abdumutalipabay0/itwalks/blob/59c70932b50e37ac60661b2d54231dcc36ed3adb/validation/README.md)：0.2 七个新智能体设计，猫0.07 m/s、100/100平地但弱舵机24/40、不能转弯；狗99/100、6mm 37/40、弱舵机22/40，10个其他种子5次落入 WITH PROBLEMS；双足恐龙100/100但6mm只34/40（门槛36），因此不是 WALKS。0.1 共24条记录，23 WALKS+1 WITH PROBLEMS；前0.2比较23/24 vs 21/24 (p=0.63)，平均35 vs28分钟，不能证明提升；规则预先冻结的32机器人步态复测双方30/32、各独有通过2例。0.1 对14台他人已造机器人的回顾仅8/14判断正确，0.2 known.json 标 open 未完成。项目作者给出反例、评测修订和模型假设（若干第三方资料只读搜索摘要且热模型脚本未发布），不可作为可靠硬件工程认证。
- [板级程序](https://github.com/abdumutalipabay0/itwalks/blob/59c70932b50e37ac60661b2d54231dcc36ed3adb/skills/itwalks/references/sketch.md)：walk 生成 Python 控制器、适配支持板卡的 .ino（Arduino、ESP32、Pico 等，特定总线/越限可能无输出）、robot.html、视频、gait/result.json、parts/report.md。源码器件尺寸、舵机表同名型号与参数出处有实测/类似型号估计/厂商标称差异。固件只在电脑编译并对模拟舵机/脉冲与指令执行，未上板；agent 产出的 STL/真实适配从未经过实物制作验证。

## 本次独立核对

固定提交源码 13 个 Python 文件 AST 通过；将原 CMA 类隔离到 NumPy 合成四维二次目标，80代误差约3.23e-14，验证其基本数值优化而非步态成功。官方 tests/test_solid.py 的20项中19项通过（其中1项首次因稀疏检出缺示例，补齐后复测通过），剩余 test_pup 因环境未安装 MuJoCo 无法运行；未执行完整 MuJoCo 4.x 试验。验证结果均以作者原始记录标注。

## 对 wiki 的映射

- [itwalks](../../wiki/entities/itwalks.md)：低维步态优化、独立仿真评测、工程交付边界。
- [CMA-ES](../../wiki/methods/cma-es.md) 与 [移动运控](../../wiki/tasks/locomotion.md)：小型舵机机器人的黑箱优化实例。

# itwalks：小型舵机腿足机器人的智能体设计与步态搜索

- **类型：** repo
- **项目页：** https://abdumutalipabay0.github.io/itwalks/
- **代码：** https://github.com/abdumutalipabay0/itwalks
- **作者 / 维护：** GitHub 用户 abdumutalipabay0；独立开源项目，MIT（LICENSE）。
- **历史固定版本（v0.2.0）：** [59c70932b50e37ac60661b2d54231dcc36ed3adb](https://github.com/abdumutalipabay0/itwalks/tree/59c70932b50e37ac60661b2d54231dcc36ed3adb)，代码版本 0.2.0。
- **本次更新：** 2026-12-31；[v0.4.0 发布](https://github.com/abdumutalipabay0/itwalks/releases/tag/v0.4.0)，2026-12-27 发布，固定提交 [7fe35070ab3c731123ceaee3bc4ffc4fdcec44da](https://github.com/abdumutalipabay0/itwalks/tree/7fe35070ab3c731123ceaee3bc4ffc4fdcec44da)；作者补充见 [Issue #5151](https://github.com/ImChong/Robotics_Notebooks/issues/5151#issuecomment-8129080645)。
- **入库日期：** 2026-12-26（Issue [#5151](https://github.com/ImChong/Robotics_Notebooks/issues/5151)，作者建议收录）。
- **核对范围：** 官方项目页完整公开文字、README、SKILL.md、validation/README 与 EXAM.md 评测协议及变更日志、robot-json.md、walk-and-exam.md、sketch.md、print.md；脚本 itwalks.py 核对 CMA、Layout、train/practise/choose、evaluate、cmd_walk、controller、sketch 与机器人读取/输出入口；solid.py 核对几何库 API；69 项舵机参数表及 validation/results.json 24 条旧版本记录、known.json 状态和板级模拟测试入口。未通读每一份外部舵机数据表、未运行完整仿真、未播放全部画廊视频或测量真机。
- **v0.4.0 增量核对范围：** 官方发布说明、README、机器狗 README/NOTES/AGENTS、robot-dog.md、MCP 文档、两套 walk/report、实际 CLI cmd_dog、dog.py 参数和建模入口、bench.py model/write/check、change.py learn/change/verdict、project.py、strength.py、program.py 及相关单测/协议入口；对比两套发布 MJCF/URDF。未运行完整 MuJoCo、实体打印、刷写或电机实测。发布二进制只核实资源清单，未下载/烧写。
- **通读：** 已完成
- **知识页：** [itwalks 独立详情节点](../../wiki/entities/itwalks.md)

## 原文与实现核对

- [SKILL.md](https://github.com/abdumutalipabay0/itwalks/blob/59c70932b50e37ac60661b2d54231dcc36ed3adb/skills/itwalks/SKILL.md)：编程智能体根据需求产生 robot.json/MJCF/URDF，check 核对质量和形态，walk 搜索与评测；零件设计由智能体负责。solid.py 生成舵机槽、测试件及网格，不保证实际打印配合。
- [itwalks.py](https://github.com/abdumutalipabay0/itwalks/blob/59c70932b50e37ac60661b2d54231dcc36ed3adb/skills/itwalks/scripts/itwalks.py)：CMA 类自己实现无梯度协方差搜索，Layout 可设镜像同步/交替或自由参数；每关节偏置、基频正余弦与二次谐波，可叠加最多六维 IMU 姿态/速率反馈，少于四足默认启用（可禁用，非所有双足案例都用 IMU）。控制周期 20 ms，评测普通物理步5 ms、精细物理1 ms。三轮候选由理想场景逐步加入扰动，选择使用另一个随机流的场景；初始搜索预算 10000（少于四足24000），按 gait×world rollout 计数而非梯度步，可多次重试，最终独立 exam。适应度 .6 平均+.4 最差及跌倒、过载、参数正则等惩罚。
- [EXAM.md](https://github.com/abdumutalipabay0/itwalks/blob/59c70932b50e37ac60661b2d54231dcc36ed3adb/validation/EXAM.md)：100场景10秒联合扰动（摩擦0.5–1.2、质量0.8–1.2倍、迟滞0/20/40ms、间隙、IMU噪声、初始偏差、外力等），另有起立/站立、停止重启、6mm起伏、热代理、40弱舵机场景、载荷与精细步长。90%不是实体成功概率；固定评测种子可能被 Agent 多轮选型间接利用，另种子复查结果更关键。弱舵机45–60%的40场景不改变主 verdict；热判据36%/50% 为 RMS扭矩相对标称堵转扭矩代理和外推，不是实测温度。
- [validation/README](https://github.com/abdumutalipabay0/itwalks/blob/59c70932b50e37ac60661b2d54231dcc36ed3adb/validation/README.md)：0.2 七个新智能体设计，猫0.07 m/s、100/100平地但弱舵机24/40、不能转弯；狗99/100、6mm 37/40、弱舵机22/40，10个其他种子5次落入 WITH PROBLEMS；双足恐龙100/100但6mm只34/40（门槛36），因此不是 WALKS。0.1 共24条记录，23 WALKS+1 WITH PROBLEMS；前0.2比较23/24 vs 21/24 (p=0.63)，平均35 vs28分钟，不能证明提升；规则预先冻结的32机器人步态复测双方30/32、各独有通过2例。0.1 对14台他人已造机器人的回顾仅8/14判断正确，0.2 known.json 标 open 未完成。项目作者给出反例、评测修订和模型假设（若干第三方资料只读搜索摘要且热模型脚本未发布），不可作为可靠硬件工程认证。
- [板级程序](https://github.com/abdumutalipabay0/itwalks/blob/59c70932b50e37ac60661b2d54231dcc36ed3adb/skills/itwalks/references/sketch.md)：walk 生成 Python 控制器、适配支持板卡的 .ino（Arduino、ESP32、Pico 等，特定总线/越限可能无输出）、robot.html、视频、gait/result.json、parts/report.md。源码器件尺寸、舵机表同名型号与参数出处有实测/类似型号估计/厂商标称差异。固件只在电脑编译并对模拟舵机/脉冲与指令执行，未上板；agent 产出的 STL/真实适配从未经过实物制作验证。

## v0.4.0 增量核对

- [发布说明](https://github.com/abdumutalipabay0/itwalks/releases/tag/v0.4.0) 显示 4 个 ESP32 家族 `.bin`、MCP bundle、固件 ZIP 和校验清单，MIT 许可仍见固定版本 LICENSE。README 介绍可打印的十二舵机版；公开固件并非实际实体成功验收。
- [cmd_dog.py](https://github.com/abdumutalipabay0/itwalks/blob/7fe35070ab3c731123ceaee3bc4ffc4fdcec44da/skills/itwalks/scripts/itwalks_core/cmd_dog.py) 新建项目优先用 clone 的 `project.py`，否则下载成品 ZIP；复用 `write_numbers` 精确改参数并用 `run_in` 运行 `change.py`。新建无需完整重新训练，现有目录的完整 rebuild 才重新核对。`--quick` 明确没有新步态/程序/强度结论。
- [dog.py](https://github.com/abdumutalipabay0/itwalks/blob/7fe35070ab3c731123ceaee3bc4ffc4fdcec44da/dog/dog.py) 定义参数及零件，[bench.py](https://github.com/abdumutalipabay0/itwalks/blob/7fe35070ab3c731123ceaee3bc4ffc4fdcec44da/dog/bench.py) 经 `weights`、`print_files`、`model` 与 `guide` 输出 STL/3MF、MJCF、URDF、BOM/手册，视觉网格和碰撞近似分开。[change.py](https://github.com/abdumutalipabay0/itwalks/blob/7fe35070ab3c731123ceaee3bc4ffc4fdcec44da/dog/change.py) 尝试 `gentle.py` 软化旧步态并用 `walk --walks 0` 做考试，必要时再搜索；随后生成实际配置程序、载荷/强度/运动碰撞报告。检测到失败时保留最后良好设计备份；仅打印床变更不改动力学。强度为简化数值估计，步态热负载不是真实温度。
- [DS3235 模拟报告](https://github.com/abdumutalipabay0/itwalks/blob/7fe35070ab3c731123ceaee3bc4ffc4fdcec44da/dog/walk/report.md) 100/100 联合扰动，0.25 m/s，40/40 起伏，26/40 弱舵机，WALKS；[MG996R 模拟报告](https://github.com/abdumutalipabay0/itwalks/blob/7fe35070ab3c731123ceaee3bc4ffc4fdcec44da/dog/mg996r/walk/report.md) 98/100，0.17 m/s，40/40 起伏，30/40 弱舵机，70% 扭矩起身 38%/62%，WALKS WITH PROBLEMS。使用各自重量/舵机/电池参数，条件并非配对可比；与 0.2 版图库狗不同。[设计笔记](https://github.com/abdumutalipabay0/itwalks/blob/7fe35070ab3c731123ceaee3bc4ffc4fdcec44da/dog/NOTES.md) 明确材料、舵机外壳与打印公差存在估算；[robot-dog 指南](https://github.com/abdumutalipabay0/itwalks/blob/7fe35070ab3c731123ceaee3bc4ffc4fdcec44da/skills/itwalks/references/robot-dog.md) 明确不知有任何已制造实例，建议先验证单腿。
- [MCP](https://github.com/abdumutalipabay0/itwalks/blob/7fe35070ab3c731123ceaee3bc4ffc4fdcec44da/docs/mcp.md) 七个工具；外部 Python 代码以本机权限运行，文档要求可信执行，不是隔离沙箱。已提供浏览器烧录页面、板端协议和手机校准方式，不等同于实体测试。

## v0.4.0 本次独立核对

固定提交 16 个相关 Python 文件 AST 解析通过；从实际 cmd_dog.py 隔离提取 `places/spot/write_numbers` 等函数，9/9 参数修改断言通过（原始腿长、修改值、其余舵机尺寸不变、重复修改无效、拒绝越界且文件未染改）。两个发布模型各自 MJCF 与 URDF 的 12 个 hinge/revolute 关节名称集合一致，4/4 XML 结构断言通过。未执行完整几何生成、步态搜索、强度计算、真实打印/烧录或电机运行，不能视为物理验证。

## 历史 v0.2 独立核对

固定提交源码 13 个 Python 文件 AST 通过；将原 CMA 类隔离到 NumPy 合成四维二次目标，80代误差约3.23e-14，验证其基本数值优化而非步态成功。官方 tests/test_solid.py 的20项中19项通过（其中1项首次因稀疏检出缺示例，补齐后复测通过），剩余 test_pup 因环境未安装 MuJoCo 无法运行；未执行完整 MuJoCo 4.x 试验。验证结果均以作者原始记录标注。

## 对 wiki 的映射

- [itwalks](../../wiki/entities/itwalks.md)：低维步态优化、独立仿真评测、工程交付边界。
- [CMA-ES](../../wiki/methods/cma-es.md) 与 [移动运控](../../wiki/tasks/locomotion.md)：小型舵机机器人的黑箱优化实例。

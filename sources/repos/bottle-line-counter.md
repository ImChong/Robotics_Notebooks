# Bottle Line Counter：工业瓶线计数原始资料

- **类型：** repo / 固定相机 CPU 视觉计数实验（未见配套独立论文）
- **仓库：** <https://github.com/tsuyoshi-otake/bottle-line-counter>
- **固定版本：** [4781743f2be7cd49b927f7ad9b965cf567054e7e](https://github.com/tsuyoshi-otake/bottle-line-counter/tree/4781743f2be7cd49b927f7ad9b965cf567054e7e)，2027-01-02 JST；项目方 LICENSE 署名 Tsuyoshi Otake，未确认机构归属。
- **核对范围：** 完整主 README、firmware/heuristic/README.md 实验报告、docs/training.md、docs/verification.md、LICENSE、DATASET_LICENSES、THIRD_PARTY_LICENSES、模型台账、部署配置、核心 Tiny5K codec/推理/跟踪/计数、启发式训练/推理/双核调度/验证入口、公开时延与准确率日志。源码针对关键调用链及结果口径核对，不宣称逐行审计全部实现。
- **通读：** 已完成

## 官方资料及发布物

- [v0.3.0 Dense4 权重及演示](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/tag/v0.3.0)；[4,422 B 模型文件](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/v0.3.0/cnn_dense4.bin)，[模型台账](https://github.com/tsuyoshi-otake/bottle-line-counter/blob/4781743f2be7cd49b927f7ad9b965cf567054e7e/models/registry.json)。
- [heuristic-v0.1.0 单文件 C、回放及报告](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/tag/heuristic-v0.1.0)，[完整实验报告](https://github.com/tsuyoshi-otake/bottle-line-counter/tree/4781743f2be7cd49b927f7ad9b965cf567054e7e/firmware/heuristic)；[原始记录](https://github.com/tsuyoshi-otake/bottle-line-counter/tree/4781743f2be7cd49b927f7ad9b965cf567054e7e/firmware/heuristic/evidence)。
- [S3 v0.1.0](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/tag/esp32s3-v0.1.0)、[P4 v0.2.0](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/tag/esp32p4-v0.2.0)；回放镜像是模拟器专用，不应烧录实机。
- [训练](https://github.com/tsuyoshi-otake/bottle-line-counter/blob/4781743f2be7cd49b927f7ad9b965cf567054e7e/docs/training.md)、[验证与生成](https://github.com/tsuyoshi-otake/bottle-line-counter/blob/4781743f2be7cd49b927f7ad9b965cf567054e7e/docs/verification.md)、[数据条件](https://github.com/tsuyoshi-otake/bottle-line-counter/blob/4781743f2be7cd49b927f7ad9b965cf567054e7e/DATASET_LICENSES.md)、[第三方许可](https://github.com/tsuyoshi-otake/bottle-line-counter/blob/4781743f2be7cd49b927f7ad9b965cf567054e7e/THIRD_PARTY_LICENSES.md)。

## 复现边界及方法

同一 1920×1080/25 fps/517 帧公开录像（[Capping machine in action](https://commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm)，Work With Sounds / La Fonderie，CC BY 3.0），四个物理瓶子。训练 29 帧/116 框、校正 6 帧/22 框、后段 15 帧/18 框，属于同一录像的时间切分而非独立视频或独立物体，标注由助手视觉复核而非两人复核。Dense4 先训练本项目教师后蒸馏；量化感知训练、校准事件阈值；512×192 单帧、64×24 输出格、中心分数与偏移、宽高参数。模型含对称 INT4 卷积权重 6,860 个（3,430 B）、每输出通道 FP32 缩放 123 个（492 B）、半精度归一化与 bias 402 B、头部和校验 98 B，合计 4,422 B；解包为 FP32，参数占 28,244 B，不等同于 INT4 算术或 5 KB 整机内存。其余工作内存、通用代码及输入配置另计。PC CLI scripts/run_video.py → VideoProcessor.process_video → Tiny5kDetector.predict → MotionTracker.update → LineCounter.update → JSON/CSV/可选视频；Python、NumPy/SciPy/OpenCV，通常推理无需 Torch/ONNX Runtime。跟踪以两阶段高低置信关联和中心预测、IOU、尺寸门控实现；仅实际观测且确认的 ID 可更新计数；失踪超 0.8 s 解除等待，防抖与短暂 ID 断裂协调不是通用重识别保证。

Heuristic Learning 借鉴 Jiayi Weng 的思想，确定候选位置与形状规则后搜索绿通道成对像素差分：6,144 个候选中冻结 16 项（96 B 表），右半预盖瓶颈 97 处检查、至少 11 项一致；左半红盖用 R-max(G,B) 在 300 列×10 点采样，通常阈值 58，遮挡区 8。两轮校正搜索 792/2,112 组合，未使用后段选择；推理非 CNN、非运行期智能体。C split 实现 core.c + core.h + rules.h + scheduler.c；双工作核并行扫描，step() 同步后 finish() 合并、按位置/上一位移关联最多 12 条轨迹、1 s 失踪阈值；x≥661.5 px 预备，穿过 652.8 px 插值，x≤644.1 px 且 crossing y∈[270,972] 确认；不因逆向或晃动重复计。单文件 C 4,596 B 是另行汇总版，计时使用四文件版（源文件 4,664 B）。目标链接审计 S3/P4 推理、跟踪、计数和两核调度加载段 1,460/1,540 B，BSS 2,936 B，整应用 148,112/171,696 B，单帧输入 294,912 B；另需 SDK、OS、栈及图像采集，不把代码体积混同于模型文件。

## 作者记录和复核

| 范围 | Dense4 | Heuristic |
|---|---:|---:|
| S3 240 MHz 双 worker 虚拟处理时间均值 / P95 | 65.978 / 66.068 ms | 0.2574 / 0.266 ms |
| P4 400 MHz 双 worker 虚拟处理时间均值 / P95 | 39.504 / 39.526 ms | 0.1539 / 0.159 ms |
| 已知录像 5 Hz / 104 帧通行事件 | 4/4，FP=FN=0 | 4/4，FP=FN=0 |
| 同一录像 16 个标注采样帧/44 框，带 ID 的框 F1 | 0.9157 | 0.9655 |
| 后段 7 帧/9 框，带 ID 的框 F1 | 0.7143 | 0.8235 |
| 后段真实通行事件 | 1/1 | 1/1 |
| 灰度 / 红蓝交换（PC 变换录像） | 4 / 4 | 0 / 0 |
| 下移 16 px（PC 变换缩放后图像） | 0 | 0 |

Espressif ESP Emulator 1.7.0，预先在宿主截取每 5 帧一张、512×192 平面 RGB 的输入，1→2→2→1 worker 各 104 帧重复，两个芯片、两种方法共 1,664 条时间行；虚拟时间从帧映射至检测/关联/计数并解除映射，不含摄像、解码、裁切、缩放、启动、绘图和 UART 输出。重复回放不新增独立样本，虚拟时间倒数不是实机摄像 FPS。两法第二次计数均在 10.20 s 确认，快计算并未让 200 ms 观测间隔缩短。Dense4 PC FP32 单线程 100 帧测 14.09 ms/70.97 FPS，CPU Xeon Platinum 8573C，排除解码、绘制和编码。在同一录像全 517 帧 4/4 对比 OpenCV 背景差分 10 次预测、2 漏检、8 误报，后者事件 F1 0.286。独立拍摄条件的 8 张静态图 90 个标注框中 Dense4 检测 0 个（F1/AP50=0），证明迁移未解决；实际板卡、相机、能耗、真实产线 99% 精度均未测。

本次独立核查：下载 release 的 4,422 B 模型，SHA-256 39c3cba5384c40cdc51902c86a3ba7b52a10369512a088c437ce8d073f6c6150 与台账一致；原 codec 成功解包 34 tensors / 28,244 B FP32，头 98 B/有效载荷 4,324 B，CRC 验证通过。原 C 行为测试 9/9（含两瓶、倒退、暂停重启、短失踪、抖动与过期）。S3/P4 公开日志校验脚本均通过；用独立 Python 读全部 1,664 个 TIME 行，按 worker 分组计算均值，确认双 worker 时间比 256.3027× / 256.7120×，逐个回放 4 事件时间和 y 位置均在作者给定 one-to-one 门限（±0.25 s/±80 px）。另用原 verify_results.validate() 核对 frozen/source SHA、相同输入、回放一致、时延 JSON 与 CSV 完全一致；原 compare() 对四组全区间/训练/验证/测试的事件和检测数值与 accuracy.json 一致，但本地缺 TrackEval 导致 sparse MOT 的 MOTA/IDF1/HOTA 等为空，原 verifier 的 accuracy.json 整体比对未通过，不将其称为全量通过。77 个 src/firmware/scripts Python 文件 AST 语法通过。未重跑训练、ESP emulator、原视频 CPU 回放和实机。记录中检测、轨迹与时间属于同一录像回放，独立复算不等于独立采集验证。

## 许可

自研代码及发布权重 MIT；录像、裁剪及标注 CC BY 3.0，额外静态图为各自 CC BY-SA 3.0/4.0。保留媒体归属与加工说明；SDK、编译器、第三方依赖与授权另核。发布 ZIP 包含回放及图像，不在 wiki 再分发媒体和权重。

## 对 wiki 的映射

- [Bottle Line Counter](../../wiki/entities/bottle-line-counter.md)

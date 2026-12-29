# Beating Neural Nets with Code 公开代码、记录与核验

- **类型：** repo
- **网址：** <https://github.com/Trinkle23897/beating-neural-nets>
- **固定版本：** [e474aa969ba603e232554e2f2ac97b1f5824fb5d](https://github.com/Trinkle23897/beating-neural-nets/tree/e474aa969ba603e232554e2f2ac97b1f5824fb5d)
- **核验日期：** 2026-12-29
- **许可证：** 固定 root 文件树 567 路径未见总 LICENSE/NOTICE/COPYING；Unitree 场景的 pen-spin.txt/robot.txt 都是署名 BSD-3-Clause；EnvPool 官方 Apache-2.0，代码公开不等于此主仓获得全部复制/商业授权。第三方引擎/模型、数据、ROM 独立许可。
- **资源：** 官方 Git LFS 存模型、预测数组与 Go self-play；ImageNet 6.3 data.pt 指针 65,197,749 B、sha256 a4464d7572c30c4390dc0676ef354e207d60446f52ada644ebe590c4a21ff001；只核对指针未下载该权重。Unitree scene.npz 已获取 4,351,182 B，SHA256 04d32013c179d2f3272e0d4bb07e473465a25f9193ab30be94ae449903fd22cc 与指针一致。
- **核对范围：** 公开 README、A.1–A.7 复现文档及重点策略/验证入口、EnvPool tag v1.4.0（[3baecd0c](https://github.com/sail-sg/envpool/tree/3baecd0ce50c0e9b1664b4a9e291ed0c8e68dd74)）的 MuJoCo 906 行规则策略和开发说明。目标文件与固定 Git blob 或 LFS SHA 一致；未逐仓所有模型、历史候选、二进制或第三方数据。原文博客归档见旁页。

## 真实入口和已执行核验

| 入口 | 核验 |
|---|---|
| verify.environment() | 原标准库函数实际重算3,472 Atari、2,816 MuJoCo，53/2/2、19/1/37、7/1/3 对照，HalfCheetah 五开始14,921.29；不等于运行物理环境 |
| verify.vision() | 原标准库函数实际重算两套 ImageNet valid/V2 per-image 预测、延迟、类映射一致性及4 CV 作者 JSON；6.3 32997/41948正确、p95 20.77ms，V2 5212/7143正确。未运行 CUDA 或重拟合 |
| verify.go(), verify.go_elo() | 原函数检查每轮和 held-out 记录、配对种子、候选 source SHA/weights LFS pointer、Elo 汇总；6.3 384/279/64 out of 512。未重新对弈或执行完整 go/replay.py |
| cifar100/no-imports/results/recount.py | 解压原 manifest/逐图预测到工作目录，原脚本重算32行 val/test、预测 SHA256 全部匹配；不运行图像分类器或证明部署包字节全量真实可用 |
| 19 个选取 Python 文件 | AST 全通过，包含 EnvPool 11 MuJoCo 规则；两份 365 byte Python 策略各32组合成输入，通过 48×22 有限角度、8唯一姿态形状检查 |
| unitree/eval.py | 原 CPU 仿真 evaluator、scene.npz、两份 play(eye)，MuJoCo3.15.0、NumPy2.3.5、x86_64，三个设置固定种子 845230–845261 的前32组。尝试默认128，达到共同32时停止，统计固定前32而非完整128；名义29/32；粗笔原30/32、调整30/32；30双通过2双失败，与作者GPU1024不同。无真机测试。 |

`unitree/eval.py` 的 `play` 入口只读一次 eye，返回 intro/loop。8姿态×22角，字符解码步长0.014 rad，48 tick/周期，每姿态6 tick；控制每20ms、物理每5ms、60s，动态摩擦仿真每步更新。GPU独立试验任务文件 `prompts/unitree/TASK.md` 则要求 `plan(eye)` 行对应(3000,22)目标、Warp solver 100迭代、1024 batch，区别 CPU wrapper `play`。

ImageNet 6.3 `imagenet/6.3/model/model.py` 中 `Recognizer` 以 CUDA Tensor 执行九尺度特征、PCA与GMM统计、量化线性分类和top25校正，`load` 以 weights_only=True 读取参数；不是调用神经网络模型。训练 `freeze.md` 描述 992 GMM（9 Lloyd / 15 EM）、分块 Cholesky、1/2 bit 方向权重和4bit重排。

## 对 wiki 的映射

- [Beating Neural Nets with Code](../../wiki/entities/beating-neural-nets-with-code.md)
- [作者正文+附录](../blogs/beating-neural-nets-with-code.md)

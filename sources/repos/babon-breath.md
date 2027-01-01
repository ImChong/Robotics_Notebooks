# BREATH — Building Realistic, Editable, Anatomical Twins of Humans

- **项目/代码：** https://github.com/Babon-Innovations-b-v/breath
- **核对版本：** 1ff2dfeb1f856bf5d81acb502e541540ce5f4274（2026-12-12），机构 Babon Innovations B.V.（荷兰）。
- **配套：** [MOTOR](https://github.com/Babon-Innovations-b-v/motor)、[SCORE](https://github.com/Babon-Innovations-b-v/score)、[score_lib](https://github.com/Babon-Innovations-b-v/score_lib)、[公开素材仓](https://huggingface.co/datasets/Babon-Innovations-b-v/score-lib)（HF API 证实公开/非 gated，revision b3f7fc8249d9ee2c5b5ca9e974130bc62e31d461，数据卡 MIT；单项许可需核查）、[作者发布的 demo](https://github.com/Babon-Innovations-b-v/score/releases/tag/people-2026-12-12)。
- **核对范围：** BREATH README、完整 docs/bible.md、CONTEXT.md、pyproject.toml，关键源码 own_body.py、person/record.py、person/peel.py、person/peel_motor.py、body_layer/motor_job.py 的接口/关键实现与样例 a_stairwell_woman.json；核对迁移前 SCORE 880e94717 的 tools/characters/person/route.py 文档和入口，以及 SCORE/score_lib README 和 release 元数据。未发现 BREATH 专门论文；未逐行阅读全部模型、布料求解和 Blender 模块、未下载全部素材或播放视频，未运行完整生成。
- **通读：** 已完成

## 主干

- [官方架构文档](https://github.com/Babon-Innovations-b-v/breath/blob/1ff2dfeb1f856bf5d81acb502e541540ce5f4274/docs/bible.md) 将人物生成与 SCORE 调度、MOTOR 内部人体逆动力学分离。
- [own_body.py](https://github.com/Babon-Innovations-b-v/breath/blob/1ff2dfeb1f856bf5d81acb502e541540ce5f4274/breath/generated/own_body.py) 使用 SAM 3D Body 的 MHR 形态及 posed mesh，经 SOMA-X PoseInversion 和已给定身高定标，对 TRELLIS.2 完整人物 mesh 进一步优化。另有头部 close-up、头发/眼球、衣服和鞋建模；不是仅一张图文件、零额外资产/几何约束的无条件全自动重建。
- [SCORE route.py](https://github.com/Babon-Innovations-b-v/score/blob/880e94717/tools/characters/person/route.py) 要求 --sources 和人物 record，串行 body/frames/shoes、衣物 carry→sheet→Newton、bind→render；[样例 record](https://github.com/Babon-Innovations-b-v/breath/blob/1ff2dfeb1f856bf5d81acb502e541540ce5f4274/breath/data/records/a_stairwell_woman.json) 列有人体/服装现成输入文件、人工配置的身高及材料参数。三维资产和头发等阶段独立编辑，作者以 Blender Cycles 演示。
- [peel.py](https://github.com/Babon-Innovations-b-v/breath/blob/1ff2dfeb1f856bf5d81acb502e541540ce5f4274/breath/person/peel.py) 的 lods / made 读取 own.npz、shod.npz、SOMA 拓扑，产出 27-joint SOMA rig 与 MOTOR job、targets.npz、frames.json；站脚位移用于恢复平地行走。对生成的人体，质量由体积×1000 kg/m³ 假设而非实测。 [peel_motor.py](https://github.com/Babon-Innovations-b-v/breath/blob/1ff2dfeb1f856bf5d81acb502e541540ce5f4274/breath/person/peel_motor.py) 切入指定 MOTOR 源码调用 run.run，输出后调用 teaser/prepare.py 只从求解记录渲染。
- 2026-12-12 release 1 个 21,376,788 字节 MP4，说明 299 帧步行后同序列剥离到 MOTOR 018e37d，非独立 biomechanical 验证、不同人外貌的重建精度或速度 benchmark。静态输入不包含实际运动时间序列；演示走路是生成/指定动作。

## 发布与许可

BREATH 代码 MIT，Python >=3.11,<3.13；代码、示例 JSON、测试文件可读，BREATH 自身尚无 release。完整 route 保留在 SCORE，README 的 uv sync / make tests 并非只凭照片生成全部的单命令入口。SCORE 的资产、模型推理、GPU、Blender/容器与缓存需另外获得；SAM 3D Body 权重依 SAM License、未随 BREATH 分发；SOMA-X/MHR 采用 Apache-2.0。score_lib 的 MIT 说明及条目 provenance 指出第三方许可和署名需逐个遵守，不把全部上游资源等同 MIT。已核对 release 元数据，但未用付费 GPU/外部图片生成接口。

## Wiki

- [BREATH](../../wiki/entities/project-breath.md)
- [MOTOR](../../wiki/entities/paper-motor-babon.md)

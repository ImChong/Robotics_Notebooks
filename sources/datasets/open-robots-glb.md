# Open Robots GLB 官方资产集

- **类型：** dataset
- **发布者：** CodePawl（An Xuan）
- **链接：** <https://huggingface.co/datasets/codepawl/open-robots-glb>
- **版本：** [89daf169ecc8ccefdc22c2bb44b78a7e37ae9bc9](https://huggingface.co/datasets/codepawl/open-robots-glb/tree/89daf169ecc8ccefdc22c2bb44b78a7e37ae9bc9)
- **日期：** HF API 创建于 2026-11-27 19:39 UTC，最后修改同日 22:06 UTC；2026-12-24 核对，公开且 ungated。
- **上游：** [robot_descriptions.py](https://github.com/robot-descriptions/robot_descriptions.py)，各模型原作者、许可证与版本不同。
- **核对范围：** 完整 README、LICENSES.md、metadata.jsonl（30 行）、HF API 368 项文件名清单；ANYmal D web GLB 二进制头与 JSON chunk、配套关节 JSON 全文、LimX Luna 关节 JSON 全文。未下载其余所有二进制资产或逐机核对 URDF 正运动学。
- **通读：** 已完成

## 原始资料要点

- 数据集将 30 款 URDF 机器人转化为米制、Y-up、+Z forward、地面 y=0 的铰接 glTF 2.0 GLB；作者说明原始资产共 762.8 MB。每个运动关节为轴心节点，extras.robot_joint 包含 type/axis/lower/upper/unit/parent/child，另有关节树 JSON 和 all_joints 动画；离线生成 512 px CC0 PBR 材质、几何压缩、多细节层级及凸碰撞形状。材质是重制的，并非保证复刻厂商外观。
- 核对 30 个唯一 ID、9 humanoid / 7 quadruped / 6 arm / 5 biped / 2 mobile manipulator / 1 dual arm；metadata 中每个 ID 的 8 种资产文件共 240 个路径均出现在 HF API 文件清单，30 个关节 JSON 和 30 个许可证文件均存在。许可证按原始项目记录：Apache-2.0 17 个、BSD-3-Clause 10 个、MIT 3 个；PBR 材质来自 ambientCG 和 Poly Haven，作者标为 CC0-1.0。不能把整个数据集统一声明为 MIT 或 Apache。
- 文件大小按 metadata 求和，web 88,031,108 B（88.0 MB）、mobile 36,592,112 B（36.6 MB）、engine 280,864,972 B（280.9 MB）、collision 7,819,120 B（7.8 MB）。全仓还含其余层级、预览和数据集文件；88 MB 不等于全仓大小或显存要求。
- 作者报告所有 30 机型的 8 种层级可由 three.js WebGL/WebGPU 和 Crucible 渲染，24 机型×8 层级远程复核为每引擎 192/192；Blender 5.2 对 engine/web/collision 各 30/30；converter 30/30。这里是作者的导入/渲染测试，不是动力学或关节 Jacobian 数值一致验收。
- 独立样本：下载的 ANYmal D web GLB 411,684 B，glTF 2、总长度与 metadata 相符；147 个 node 内含 14 个 revolute pivot，逐一对齐配套 JSON 的 type/axis/lower/upper/unit/parent/child；all_joints Animation 14 条 channel。sidecar 指向 [ANYbotics 上游固定提交](https://github.com/ANYbotics/anymal_d_simple_description/tree/d5bf4dc3a81af81a16b9598fc15c98e339f45a33)，元数据中的 14 DoF 是该资产活动节点口径，不等于常见真机驱动关节数。该固定上游 URDF 也已下载并解析：12 个腿部关节加 2 个 inspection_payload pan/tilt；本模型 14 个活动节点是二者之和。对照 [Robot Description Gallery Online 固定 registry](https://github.com/ImChong/Robot_Description_Gallery_Online/blob/8c8df0b1e4c480b703aa9b46298354bb43e06724/data/robots.json) ，ANYmal D 单独记录 dof=12、moving_joints=14，使用同名上游但不同提交 6adc147。未核实两个版本完整网格、正运动学一致性；未进行物理仿真和渲染复现。
- 该数据集未包含 Unitree G1（明确避免与发布者的 Menagerie GLB 资产重复）；宣传所谓 iCub 对应列表中的 IIT ergoCub SN003。完整清单、每个模型的尺寸和关节数见 metadata。

## 原始入口

- [固定版 metadata.jsonl](https://huggingface.co/datasets/codepawl/open-robots-glb/blob/89daf169ecc8ccefdc22c2bb44b78a7e37ae9bc9/metadata.jsonl)
- [逐资产许可证](https://huggingface.co/datasets/codepawl/open-robots-glb/blob/89daf169ecc8ccefdc22c2bb44b78a7e37ae9bc9/LICENSES.md)
- [ANYmal D 关节树](https://huggingface.co/datasets/codepawl/open-robots-glb/blob/89daf169ecc8ccefdc22c2bb44b78a7e37ae9bc9/joints/anymal_d/anymal_d.json)
- [Viewer 源码归档](../repos/open-robots-glb-viewer.md)

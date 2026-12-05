# NVIDIA VFlash 项目主页

- **URL：** <https://research.nvidia.com/labs/lpr/vflash/>
- **技术报告：** <https://research.nvidia.com/labs/lpr/vflash/assets/paper/vflash.pdf?v=20261105-2>
- **代码按钮：** <https://github.com/NVlabs/Eagle/tree/main/Embodied>
- **核查日期：** 2026-12-05

项目页给出视觉规划、WAM 仿真与时延测量。此前代码入口只看到 LocateAnything；本轮在 [Eagle Embodied 固定版本](https://github.com/NVlabs/Eagle/tree/06edcff802dbdd167d196c7a1c5b44929e07d951/Embodied) 确认 [VFlash 文档](https://github.com/NVlabs/Eagle/tree/06edcff802dbdd167d196c7a1c5b44929e07d951/Embodied/document/vflash)、[生成实现](https://github.com/NVlabs/Eagle/tree/06edcff802dbdd167d196c7a1c5b44929e07d951/Embodied/eaglevl/model/vflash)、[训练脚本](https://github.com/NVlabs/Eagle/tree/06edcff802dbdd167d196c7a1c5b44929e07d951/Embodied/shell/vflash)、[评测入口](https://github.com/NVlabs/Eagle/tree/06edcff802dbdd167d196c7a1c5b44929e07d951/Embodied/evaluation/vflash) 已发布，软件采用 Apache-2.0。VFlash 的 target 与 drafter 权重仍标为待发布，不能拿同仓的 LocateAnything 权重代替。模型许可条件独立。

核对生成入口、图元解析和检查点绑定。以仓库原始 Python 模块在 CPU 验证合法块、无调用、布尔块长和过短块长四例；没有加载权重或运行 Jetson、MolmoSpaces。

## 对 wiki 的映射

- [VFlash](../../wiki/entities/paper-vflash.md)

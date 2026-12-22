# DexHOI 数据集卡与发布状态

- **原文：** [Hugging Face 数据集](https://huggingface.co/datasets/Leiyao-Cui/DexHOI)
- **论文：** https://arxiv.org/abs/2611.39826
- **项目：** https://dexhoi27.github.io/
- **核对日期：** 2026-12-22。
- **核对范围：** 通过可读取的官方 HF 数据卡页面文本，通读 Download、Data format、Reading a sequence、Visualization、License、Acknowledgements 与 Citation；直接 raw README 网络请求超时，未获 gated 文件和许可证全文。未登录或接受访问协议、未下载样本、未执行代码。
- **通读：** 已完成
- **数据许可：** CC BY-NC 4.0。三个 Python 工具及 MHR_Hand 检查点 Apache-2.0；第三方材料单独遵守许可。
- **开放边界：** 页面要求登录并接受条件，下载部分明确 25 条转笔序列尚待发布。不能据论文总量宣称全部数据可无条件下载。
- **对应节点：** [DexHOI](../../wiki/entities/paper-dexhoi.md)

## 数据接口（卡片描述，未执行）

每个序列共享零基帧号；每个参与者有相机标定目录，序列分别持有 RGB、mask 和动态几何轨迹。七台外部相机世界到相机外参固定，05 第一视角世界到相机变换逐帧存储。

| 文件 | 关键内容 |
| --- | --- |
| 相机 `calibration.json` | 3×3 内参、外部相机 4×4 外参、图像尺寸 |
| `<camera>/images.mkv` | 去畸变 RGB 录像 |
| `<camera>/masks.npz` | 按位打包的手部掩码、图像尺寸、实测采集频率 |
| `05/extrinsics.npy` | T×4×4 第一视角世界到相机变换 |
| `hand_reconstruction/right_hand.npz` | MHR T×4×4 位姿、T×23 articulation、T×26 scaling、T×5 blend |
| `hand_reconstruction/right_hand_mano.npz` | MANO T×4×4 全局位姿、T×45 轴角、10 维共享 shape |
| `object_pose/<instance>.glb` / `.npz` | 纹理网格和 T×4×4 物体到世界位姿 |

位姿平移为米，网格顶点为毫米；投影前需换算并注意变换方向。数据卡列出 dataloader.py、visualize.py、mhr_hand.py 和 MHR checkpoint；未能访问、检查具体源码，因此不能核实其内部调用顺序，也未核实策略权重或训练代码发布。

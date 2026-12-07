# RealMobility-117K 官方数据发布

- **数据：** [Hugging Face](https://huggingface.co/datasets/yypx123/RealMobility-117K) · [固定发布版本](https://huggingface.co/datasets/yypx123/RealMobility-117K/tree/056af4e1f00a1a198b09455faa5faa01be274396)
- **通读：** 已完成
- **核对范围：** 官方数据卡与 revision 文件清单，核对 89 类资产、训练切片、每件资产的纹理/碰撞体/关节字段及取用方式。
- **论文：** [RealMobility arXiv v1](../papers/realmobility-117k-arxiv-2611-41540.md)。
- **仓库：** [发布仓](../repos/realmobility-117k.md)。
- **对应节点：** [RealMobility-117K](../../wiki/entities/paper-realmobility-117k.md)。

共 117,130 资产，官方卡列 72,290 个转动、125,007 个移动、19,211 个可分离部件。类别 tar 内包含分部件纹理与凸碰撞几何的 GLB、关节/动力学元数据 JSON 和打开状态的预览图；单位为米，Z 轴朝上，资产以闭合状态存储。

公开可下载与授权范围不同。该 revision 的数据卡未标注明确许可证；不要据此推定资产可任意再分发或商用。

只读抽查：固定版本 `categories.csv` 的 89 行计数合计 117,130；`lists/realmobility10k.txt` 包含 9,854 个 ID，与论文表 4 训练切片一致。未下载整套资产或运行训练。

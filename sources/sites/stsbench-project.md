# STSBench 官方项目页与数据卡核查

- **原文：** <https://lrp-ivc.github.io/STSBench/>
- **论文：** <https://arxiv.org/abs/2506.06218>
- **代码：** <https://github.com/LRP-IVC/STSBench>
- **数据：** <https://huggingface.co/datasets/ivc-lrp/STSBench>
- **通读：** 已完成
- **核对范围：** 项目页作者/机构、场景类、展示、统计、论文、代码及HF数据卡；HF API固定版本元数据及实际JSON全量解析。未逐帧查看演示视频或下载nuScenes传感器二进制。

HF revision 3d17be3d097fc059f6b5d9074d4acf88fe248861，val单一分割，非gated，CC BY-NC-SA-4.0。STSnu/STSnu.json共12,528,812字节，SHA256 a9d0f78a99afcc55b2cb9752dd1cfbd6624a4bd9c5e6c8d35f27f85e23e64e74，与LFS元数据一致；解析971条与43种唯一scenario；按agent/other_agent是否存在分别得到Ego102、Ego-to-Agent120、Agent391、Agent-to-Agent358。数据记录含相机和LiDAR帧路径、ego/agent真值、候选负例，而非完整原始影像。原始nuScenes需另行合法获取和核查许可。网页使用CC BY-SA4.0不代表数据库同许可。

- [正式论文归档](../papers/stsbench-neurips-2025.md)
- [源码归档](../repos/stsbench.md)

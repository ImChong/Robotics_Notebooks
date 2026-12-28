# DGSfM 官方代码归档

- **类型：** repo
- **链接：** [sithu31296/DGSfM](https://github.com/sithu31296/DGSfM)
- **固定版本：** [72bafccc21874af7997481e11fdf317a9c587252](https://github.com/sithu31296/DGSfM/tree/72bafccc21874af7997481e11fdf317a9c587252)，2026-12-18（update citation）
- **论文：** [arXiv:2607.09507v3](https://arxiv.org/abs/2607.09507v3) · [论文归档](../papers/dgsfm-arxiv-2607-09507.md)
- **项目页：** [DGSfM](https://dgsfm.github.io/) · [项目页归档](../sites/dgsfm.md)
- **许可：** pyproject 声明 MIT，当前仓库根目录未见 LICENSE 正文；vendored DUSt3R 存在自己的 LICENSE，依赖和模型权重条款分别核查。
- **核对范围：** README、pyproject、ETH3D 等配置默认值、priors 入口（monodepth/disambiguation/dense_match/feats_corrs/colmapdb）、全局主入口 run_sfm_colmapdb.py、数据结构及 viewgraph、RePoseD 包装器、尺度平均/全局定位/BA、几何函数及输出评测入口，40 个核心 Python 源码 AST 解析成功。原始函数提取后实际数值测试 4/4 通过（不导入完整包、不做 GPU 重建），2026-12-28。
- **通读：** 已完成

## 环境和调用

README 推荐 Python3.12 + CUDA12.8 + Torch2.8 + cuDSS0.5.0.16 和 BAE 或对应新版本依赖。MoGe、LoMa、RoMa 等来自第三方；Doppelgangers++ 需人工下载 [checkpoint](https://huggingface.co/doppelgangers25/doppelgangers_plusplus/tree/main) 放入 third_party/checkpoints；未下载或测试权重。其他模型首用下载。代码不是独立训练权重、真实机器人在线 SLAM 或全套基准数据发布。

依次运行 priors/monodepth.py、disambiguation.py、（RoMa 才运行 dense_match.py）、feats_corrs.py、colmapdb.py，再 run_sfm_colmapdb.py。HDF5 与数据库存中间特征、深度、置信度、匹配；相机内参、位姿、点云以 COLMAP 文本输出。实际入口仅 ETH3D/IMC2021 自动触发 GT 位姿评测。

## 版本差异与独立验证

- 当前源码 `compute_bidir_relative_depth_scale_errors` 两方向误差取平均；`filter_inliers_by_depth_consistency` 没有第二个显式独立像素重投影门槛（求解器另外约束重投影）；`verify_triplets` 取中位支持分数并可放松阈值以维持连通性，几何 cycle computed 但不参与当前剔除。论文 eq8 和三元组公式不应直接当快照行为。
- ScaleAveraging 以最大生成树初值、固定根、加权 log incidence、SciPy least_squares Huber 以及按已施加尺度的比例更新深度；全局定位使用缩放平移传播和轨迹点算术均值，和论文 Eq16 中位数不同。BA 优化焦距/位姿/点、固定根，重复三次并过滤误差。
- ETH3D 配置覆盖 depth_error_threshold 0.3、inlier ratio 0.25、GP 100；默认 SA 10、RePoseD reprojection_error 12、triplet min_edge_score 0.3、RANSAC 最少 1000 最大 10000，与论文超参数（30/16/0.6/1000）不同。
- 实际执行：AST 提取固定版本原始 focal2intrinsic、lift_and_transform、compute_bidir_relative_depth_scale_errors，以 NumPy2.3.5、合成几何和 SimpleNamespace 形参测试两种点坐标变换、双向尺度一致误差=0、两倍深度不一致误差=0.75，4/4 断言通过（浮点容差 1e-6）。40 个核心文件 AST 语法解析通过；无 torch、PoseLib、pycolmap 等运行依赖，不宣称全量单测、重建或评测通过。

- **对 wiki 的映射：** [DGSfM](../../wiki/entities/paper-dgsfm.md)

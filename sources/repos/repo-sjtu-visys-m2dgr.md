# SJTU-ViSYS/M2DGR：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/SJTU-ViSYS/M2DGR
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交下的仓库目录结构、`README.md`、`LICENSE`、`calib/calibration_results.txt` 与 `config/module_sam.launch`。
- **通读：** 已完成
- **核对的提交：** `44acebee11a750768fee140bdcfce52209860f4b`
- **README：** https://github.com/SJTU-ViSYS/M2DGR/blob/44acebee11a750768fee140bdcfce52209860f4b/README.md
- **维护方短描述：** M2DGR： a Multi-modal and Multi-scenario Dataset for Ground Robots(RA-L2021 & ICRA2022)
- **核对结论：** 该仓库为上海交通大学 ViSYS 实验室发布的地面机器人多模态多场景 SLAM 数据集《M2DGR》（IEEE RA-L 2021 & ICRA 2022）的官方主页、真值轨迹与标定配置仓库。数据集包含 36 条总计约 1TB 的室内外序列（涵盖电梯、全黑房间、广场街道等挑战场景），同步采集 6 路环视鱼眼、朝天鱼眼、针孔彩色相机、红外相机、事件相机、VI-sensor、32 线 LiDAR、双 IMU 与消费级/RTK GNSS；仓库内直接托管 TUM 格式真值轨迹（`GT/*.txt`）、传感器内外参标定（`calib/calibration_results.txt`）以及适配 `lvi_sam` 等外部算法的启动与参数模板（`config/`）。仓库采用 MIT 协议（商业用途另需联系作者）；本次仅做静态文档与配置文件核对，未下载 rosbag 大文件或运行外部 SLAM 算法评测。
- [README.md](https://github.com/SJTU-ViSYS/M2DGR/blob/44acebee11a750768fee140bdcfce52209860f4b/README.md)
- [config/module_sam.launch](https://github.com/SJTU-ViSYS/M2DGR/blob/44acebee11a750768fee140bdcfce52209860f4b/config/module_sam.launch)
- [LICENSE](https://github.com/SJTU-ViSYS/M2DGR/blob/44acebee11a750768fee140bdcfce52209860f4b/LICENSE)

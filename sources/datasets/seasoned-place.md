# Seasoned Place 数据集

- **入口：** https://huggingface.co/datasets/Y-Jang/seasoned-place
- **固定版本：** bb4660425a443c34badc653172b5ab6302f3555b，HF API 显示 2026-12-25 修改，private=false、gated=false。
- **许可：** CC BY-NC-SA 4.0，数据非商业限制，不等于评测仓 MIT。
- **核对范围：** 2026-12-28 实际读取 HF API 与文件列表、固定版本 README、office/manifest.json 与 conference_room/manifest.json；清单确认办公室119 sessions、237 captures、251实例、1080 meshes；会议室61 sessions、122 captures、111实例、908 meshes。未下载传感器/完整 meshes。
- **体积：** 数据卡854GB（办公室627GB、会议室227GB）；HF API usedStorage 851,374,126,507 bytes、37,997个文件记录。仅 benchmark 所需排除 SEMI 的官方命令仍约443GB，SLAM README 的两次 session 示例约3.6GB。二进制和完整数据未下载。
- **格式：** SPARSE / SEMI RGB-D、LiDAR、IMU、标定、轨迹、语义网格、实例 pose、场景图、场景 delta、事件与对象历史。每个 capture 三类传感器文件夹被独立 zip 存档，官方 unzip_all.py 解压。
- **边界：** DENSE 标注参考扫描未发布；数据是脚本活动后静态场景的重访，不是整段人类行为轨迹。部分补全网格、遮挡物体位置由生成/规则推断；GT轨迹由多传感器优化估计而非动捕。

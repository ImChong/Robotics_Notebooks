# MirrorLife — 和机器人住进同一个家

- **类型：** 可交互虚拟住宅、仿真与可编辑资产工具链（不是论文）
- **仓库：** <https://github.com/Mosi-AI/MirrorLife>
- **项目主页：** <https://mosi-ai.github.io/MirrorLife/>
- **数据资产：** <https://huggingface.co/datasets/umiskky/MirrorLife-Assets>
- **项目发起人：** Xinlong Ding、Hongwei Yu、Zijian Pan、Yeqing Shen、Yehui Tang（官网署名）
- **核验版本：** [93c569266d5dcd7b2ead2c6e5c309fd1b21b112c](https://github.com/Mosi-AI/MirrorLife/tree/93c569266d5dcd7b2ead2c6e5c309fd1b21b112c)（2026-12-26）；资产库 [28cb9e1779558c21766bfda1c9b5db380dba4b59](https://huggingface.co/datasets/umiskky/MirrorLife-Assets/tree/28cb9e1779558c21766bfda1c9b5db380dba4b59)
- **许可证：** 自研代码 Apache-2.0，标注为自研开发资产、动作及轨迹 CC BY 4.0；第三方内容、影视素材、品牌、Windows 游戏和 UE 另行授权。
- **核验日期：** 2026-12-26
- **通读：** 已完成
- **核对范围：** 官网公开 HTML 正文完整读取（HTTP 200），中英 README、Unreal 中文启动指南、开发指南、内部实验与路线、工程地图、许可和致谢、居民回放与回球复验文档全文，源码树 592 文件；核查 RLC1 motion、GLB 绑定、replay/stage 脚本、CMake 测试入口及资产许可、公开索引与真实茶动作二进制。未逐文件通读 592 个文件的全部 UE C++，未逐帧观看影片、在线试玩或下载完整 6.26 GB 工程及 Windows 7.47 GB 游戏。
- **源码状态：** UE 工程/C++、Python SDK、离线 C++ 球路与巡扫示例、资产分包与开发工具公开；统一训练接口、长期记忆、自主学习及部分物性仿真仍为路线目标。
- **知识节点：** [MirrorLife](../../wiki/entities/mirrorlife.md)

## 一手来源

- [官网](https://mosi-ai.github.io/MirrorLife/)，[开发指南](https://github.com/Mosi-AI/MirrorLife/blob/93c569266d5dcd7b2ead2c6e5c309fd1b21b112c/docs/development.md)，[实验与路线](https://github.com/Mosi-AI/MirrorLife/blob/93c569266d5dcd7b2ead2c6e5c309fd1b21b112c/docs/inside.md)
- [UE 工程](https://github.com/Mosi-AI/MirrorLife/blob/93c569266d5dcd7b2ead2c6e5c309fd1b21b112c/Unreal/README.md)，[工程地图](https://github.com/Mosi-AI/MirrorLife/blob/93c569266d5dcd7b2ead2c6e5c309fd1b21b112c/docs/engine-map.md)
- [动作读取](https://github.com/Mosi-AI/MirrorLife/blob/93c569266d5dcd7b2ead2c6e5c309fd1b21b112c/src/residents/motion.py)，[动画绑定](https://github.com/Mosi-AI/MirrorLife/blob/93c569266d5dcd7b2ead2c6e5c309fd1b21b112c/src/residents/glb.py)，[回放与拼场景](https://github.com/Mosi-AI/MirrorLife/tree/93c569266d5dcd7b2ead2c6e5c309fd1b21b112c/examples/residents)
- [回球复验](https://github.com/Mosi-AI/MirrorLife/blob/93c569266d5dcd7b2ead2c6e5c309fd1b21b112c/examples/replay_rally/README.md)
- [资产许可](https://huggingface.co/datasets/umiskky/MirrorLife-Assets/blob/28cb9e1779558c21766bfda1c9b5db380dba4b59/LICENSE.md)，[动作索引](https://huggingface.co/datasets/umiskky/MirrorLife-Assets/blob/28cb9e1779558c21766bfda1c9b5db380dba4b59/motions/index.json)，[资产文件清单](https://huggingface.co/datasets/umiskky/MirrorLife-Assets/blob/28cb9e1779558c21766bfda1c9b5db380dba4b59/manifest.json)

## 实际复验

资产库为公开非 gated、425 文件；茶动作 tea.bin 为 1,315,064 字节，SHA-256 与官方索引相符（cc7de49dd59cf2a3f47e884c67471ddc4228b40ffab51f662bca71d35c8a7469）。用官方 replay.py 对 4.1s 的 slot 39 求得 glTF 位置 (29.429331, 1.246519, 9.078994) m，1021 帧、46 个刚体部件、60 Hz；这不是机器人关节传感器采样或真机控制频率。

Python 原仓测试 9 个运动测试、19 个资产工具测试全部通过。环境缺少 CMake，按 CMakeLists 的五个目标用 g++ C++17 直接编译并运行原测试命令，五项退出码均为 0。六拍模拟记录的预测落点最大残差 0.365 mm、包采样最大残差 0.232 mm，非真机测量。未执行 UE 或完整 GLB 场景渲染，未进行训练或真机部署。

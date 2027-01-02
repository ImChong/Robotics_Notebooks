# Link-U OS · 智元灵渠 OS Alpha 与 1.0 社区源码

- **机构：** 智元机器人（AGIBOT）
- **链接：** <https://github.com/Link-U-OS/Link-U-OS>
- **通读：** 已完成
- **核对范围：** 主仓中文 README 和六篇中文快速开始文档（索引、环境、构建、部署、操作、FAQ），训练与部署仓中文 README 主文；核对三个根 LICENSE、主仓 Git 子模块清单、训练 ONNX 导出、部署 C++/Python 观测处理、控制配置和仿真入口。源码为核心路径静态核对，不是逐行审计所有依赖或运行结果。
- **核对日期：** 2026-12-21（Alpha）；2027-01-02（1.0 入口补充）
- **主节点：** [Link-U OS](../../wiki/entities/agibot-link-u-os.md)

| 仓库 | 核对固定提交 | 源文档与实现 |
| --- | --- | --- |
| Link-U-OS | [`64ac7b08`](https://github.com/Link-U-OS/Link-U-OS/tree/64ac7b08dd609dfb463310945856419be470315a) | [中文 README](https://github.com/Link-U-OS/Link-U-OS/blob/64ac7b08dd609dfb463310945856419be470315a/README.zh_CN.md)、[完整快速开始目录](https://github.com/Link-U-OS/Link-U-OS/tree/64ac7b08dd609dfb463310945856419be470315a/document/cn)、[子模块列表](https://github.com/Link-U-OS/Link-U-OS/blob/64ac7b08dd609dfb463310945856419be470315a/.gitmodules) |
| rl_training | [`8bf8fd8b`](https://github.com/Link-U-OS/rl_training/tree/8bf8fd8bbcc38d09731d1b15f894ce7388b08c3d) | [中文 README](https://github.com/Link-U-OS/rl_training/blob/8bf8fd8bbcc38d09731d1b15f894ce7388b08c3d/README.zh_CN.md)、[`export_onnx_dh.py`](https://github.com/Link-U-OS/rl_training/blob/8bf8fd8bbcc38d09731d1b15f894ce7388b08c3d/humanoid/scripts/export_onnx_dh.py) |
| rl_deploy | [`2f6f2f4d`](https://github.com/Link-U-OS/rl_deploy/tree/2f6f2f4d2a7058e527e15882fa32539baafa13a5) | [中文 README](https://github.com/Link-U-OS/rl_deploy/blob/2f6f2f4d2a7058e527e15882fa32539baafa13a5/README.zh_CN.md)、[`baseline.yaml`](https://github.com/Link-U-OS/rl_deploy/blob/2f6f2f4d2a7058e527e15882fa32539baafa13a5/deploy/rl_controllers/config/baseline.yaml)、[`AcController.cpp`](https://github.com/Link-U-OS/rl_deploy/blob/2f6f2f4d2a7058e527e15882fa32539baafa13a5/deploy/rl_controllers/src/AcController.cpp)、[`rl_deploy_basic.py`](https://github.com/Link-U-OS/rl_deploy/blob/2f6f2f4d2a7058e527e15882fa32539baafa13a5/aimrl_sdk/examples/rl_deploy_basic.py) |

- 根 LICENSE：三仓均为 Mulan PSL v2。主仓的子模块 pin 为 `rl_training@cbfdf2da`、`rl_deploy@ea036cc2`；表中的组件提交用于本次静态复核，不是递归构建清单。
- [仿真脚本](https://github.com/Link-U-OS/rl_deploy/blob/2f6f2f4d2a7058e527e15882fa32539baafa13a5/deploy/deploy_assets/scripts/start_rl_control_sim.sh)通过 AimRT iceoryx 配置启动 `rl_control_real.launch.py`，launch 的默认控制配置为 baseline。公开仓树包含其 `policy/A2/model.onnx`；没有验证模型执行与真机性能。

## 2027-01-02：AtomGit 社区源码实查

- 通过匿名 HTTPS `git ls-remote` 获取 [linku-manifests](https://atomgit.com/linku/linku-manifests) 和 [linku-cli](https://atomgit.com/linku/linku-cli) 的 main 引用，随后实际浅克隆这两仓及 hal_ethercat、hal_imu、skill-service。未调用构建脚本。
- 核读范围：清单 README、全部 XML、QEMU 与两套 A3 board YAML、构建配置说明；CLI README、版本/许可证及工作区 init/sync 实现；HAL 和 Skill 仓 README 相关段落、根 LICENSE 及目录。未逐行审计五个源码仓，未运行软件。Linux、AimRT 等其余 51 个清单项目仅核实 Git 引用可达。
- `linku-manifests` @ `b6eede7aea7b6f598ee15749cc11e01b9bc393e5`，MIT（COPYING.MIT）。提交日期 2026-12-30 11:38 +08:00，该提交将各项目 revision 改回 main。清单为 default.xml 加三个 include，54 个唯一项目全部声明 main。
- `linku-cli` @ `e13cdcad3fbc05fb1c54a69a87a6c402cd1ef84c`，版本 0.1.3，Mulan PSL v2。
- [hal_ethercat](https://atomgit.com/linku/hal_ethercat) @ `b72cf29785e99ea5b9e34aef6f3f8a2caf2411a1`、[hal_imu](https://atomgit.com/linku/hal_imu) @ `32fd10a03bb0d314b1a02cd30f0c84fdcd110bf1`、[skill-service](https://atomgit.com/linku/skill-service) @ `0a867d83f3e64553bcce81552be19f470361d10c`，均已实际克隆并核对 Mulan PSL v2 根 LICENSE。
- **开放边界**：清单 README 明确厂商专有组件不包含在 default.xml 内；hal_ethercat 的 README 明确机型适配代码不在框架内，实际 backend 二进制与配置另行交付。公开 A3 MDU/HDU 配置默认 feature 仅列 ROS Jazzy 和实时内核；hal_ethercat README 所称 MDU 默认 EtherCAT feature 与本次读取的 YAML 不一致，须以目标清单和构建配置为准。尚未验证完整镜像、A3 真机或其它 51 仓许可证与依赖。
- **版本边界**：以下是 2027-01-02 匿名查询时观察到的各 main 引用，不是上游发布的固定版本组合或已完成的构建物料表。官方版本固定指南与当前 main 清单存在差异。

| 清单仓库 | 观察到的 main SHA |
| --- | --- |
| aimrt | `f2941685e81f3683e67259e0f2232e68a751ca85` |
| aimrt_comm | `90b1a4c09d3d6abf7855f66facf1c2ee105d9a27` |
| aimrt_viz | `e592827ac3d9af89a401a8f5055705df966b525a` |
| community | `f92b3abfa7dfbaa4527afef40a2223041fad1068` |
| hal_audio | `ed2c99634d1f630afad34258a9e8c677f323cc80` |
| hal_camera | `8db378debadf97f928271353b64cb0f713ebc7d7` |
| hal_common | `e02580d8ef529f2c57f0ec84e73d1538c73988a6` |
| hal_devmgr | `6a63eceedb53f48c2021bb8b78d45c6b474d5516` |
| hal_ethercat | `b72cf29785e99ea5b9e34aef6f3f8a2caf2411a1` |
| hal_gnss | `7ed926eddc384685f3e8bdc0bfa8f545c397c106` |
| hal_hand | `2406ef2715b5520899cb3be3cda1124b8441a318` |
| hal_imu | `32fd10a03bb0d314b1a02cd30f0c84fdcd110bf1` |
| hal_led | `682cc3d02adb9e3c492dcc26057efdf48457bc04` |
| hal_lidar | `efbb5495ca2376b6074193affeebac8ecc23184f` |
| hal_power | `776ba48fbdaed3a6a56edc19cbcfe26983cd0c5b` |
| hal_touch | `08be893d8ad1450c2fbae45d48ac6973566d4876` |
| hal_uwb | `e1050e2f64e241fc56a818694477774a8364ce50` |
| lerobot-runtime | `22ca5a2faceacbbaed50bf7aa211526e21b3f566` |
| linku-agent | `b425610178433c894daf12f294666fbf77712860` |
| linku-docs | `a36755c6b962f3f2d07765367030b142c004f3bd` |
| linku_protocol | `65b77f63109e232401ee8de350b67357f74a033e` |
| linux | `4563f35a655bbdd4fc06d9c41db0f3a79e7c8249` |
| meta-linku-ai | `4a27a026c4abe3b69ace108e6d03b2a78db461f1` |
| meta-linku-bootloader | `0acef150985b38a58a56efda1aa61ea9a114f53d` |
| meta-linku-browser | `f7a4f8086f6ca59da72a92ed25e551a06569eb29` |
| meta-linku-connectivity | `a950e34ca4530ec4b70b4401ae03cbf238133995` |
| meta-linku-containers | `cade01015e232f61d8ea24fae78377f318bdb730` |
| meta-linku-core | `d67d4378e38302afd12fd52d763713ee629430f8` |
| meta-linku-devtools | `05b48f76520ab435005ceae93fb06735380d65b1` |
| meta-linku-distro | `b379050c841c4bc0490e653ad06f9b9fb9009472` |
| meta-linku-ecosystem | `e0c99a6a0331828cea14d452900f1cb4a0a3c5bd` |
| meta-linku-extend-utils | `68e9e084a667e4c310c9d4024fee4a4d104b9180` |
| meta-linku-filesystems | `8b8bb23820a43b9d231b33efa9bdde99aae70910` |
| meta-linku-firmware | `e8d74f49203ec81c13af2083807f65b6a15162c7` |
| meta-linku-graphics | `311578f196859eca4dacda1899f73e2962a372f7` |
| meta-linku-hal | `3d2ce0abf81b2cf2cd64ab86178ebe3638a3f395` |
| meta-linku-kernel | `90024a59b71a8c1592278c88c3e797dc96f05051` |
| meta-linku-middleware | `4c2f704da52f2f3c5a4bb3bfcabee9e5af8fd899` |
| meta-linku-multimedia | `aab8258e82f0fb28e0129c9069c4d3e28fabbbde` |
| meta-linku-nvidia | `1210d16757f018c68019cb74272dc992389fb3a8` |
| meta-linku-packagegroups | `776abc4a8b2585cc99f0a7c0a68302c49271b95f` |
| meta-linku-python | `bdd3f12b7518af6713d8fde3c45e9d83b7026dbe` |
| meta-linku-raspberrypi | `6d544a6850f806aafde7290c2dfba0741c18ea98` |
| meta-linku-rockchip | `076633f96396b27b1e040d0bdf77c885d03dd75c` |
| meta-linku-security | `a835eaa2967e56649f3f41039a9e5781c4d1dddb` |
| meta-linku-support | `9d3ffc30be9206614c8b87383d8540d78a5b1ffe` |
| meta-linku-system-services | `901fd58b710b3c1e97eb6659d3d3851e8d7313e6` |
| meta-linku-test | `ba2194bfb254e389beb73560c734e54718cc9c31` |
| meta-linku-virtualization | `19d5b2299273ea783bbd2c94e5d6a3ac18381a14` |
| meta-openembedded | `50a7be37f8fc84990a6a94804298ccfd7e47758d` |
| meta-ros | `f4d8894e5b4f37905751036cde100431be44b333` |
| poky | `3e50d01df325c7db1a93d287b4fabb3a3cd2cec6` |
| rasprover | `0e782ea64635666dc12f9d08838e5f50ee0f10d7` |
| skill-service | `0a867d83f3e64553bcce81552be19f470361d10c` |

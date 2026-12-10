# ros/meta-ros：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/ros/meta-ros
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `63be202d268289d302ceff81bc5e87b237aa3096` 下的 `README.md`、`COPYING.MIT`、`AGENTS.md`、`docs/recipe-overrides.md`、`docs/scripts.md`、`meta-ros-common/README.md`、`meta-ros1-noetic/README.md`、`meta-ros2-humble/README.md` 与 `meta-ros2-jazzy/README.md`。
- **通读：** 已完成
- **核对的提交：** `63be202d268289d302ceff81bc5e87b237aa3096`
- **README：** https://github.com/ros/meta-ros/blob/63be202d268289d302ceff81bc5e87b237aa3096/README.md
- **维护方短描述：** OpenEmbedded Layers for ROS 1 and ROS 2
- **文档段落：** 入门指引
- **核对结论：** `ros/meta-ros` 是采用 MIT 协议开源的 OpenEmbedded/Yocto 配方层集合，用于在定制嵌入式 Linux 镜像中集成 ROS 1（Noetic）、ROS 2（Humble、Jazzy、Kilted、Lyrical、Rolling）及 Space ROS。仓库采用“自动生成 + 局部覆写”双轨维护模式：`meta-ros-common` 为手工维护基础层，而各发行版子层中的 `generated-recipes/` 由 `scripts/ros-generate-cache.sh` 与 `scripts/ros-generate-recipes.sh` 调用 `superflore` 从 `rosdistro` 自动生成；针对无法交叉编译的配方，维护者通过 `recipes-bbappends*/<pkg>/<pkg>_%.bbappend` 打补丁，并借助 `scripts/generate-world-skips.py` 与 `generate-skip-groups.py` 维护 `SKIP_RECIPE` 跳过列表，最终配合 `kas` 与 BitBake 完成镜像构建。

## 已核对的关键文件

- [README.md](https://github.com/ros/meta-ros/blob/63be202d268289d302ceff81bc5e87b237aa3096/README.md)
- [AGENTS.md](https://github.com/ros/meta-ros/blob/63be202d268289d302ceff81bc5e87b237aa3096/AGENTS.md)
- [docs/recipe-overrides.md](https://github.com/ros/meta-ros/blob/63be202d268289d302ceff81bc5e87b237aa3096/docs/recipe-overrides.md)
- [docs/scripts.md](https://github.com/ros/meta-ros/blob/63be202d268289d302ceff81bc5e87b237aa3096/docs/scripts.md)

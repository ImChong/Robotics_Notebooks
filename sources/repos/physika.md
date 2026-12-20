# Physika 官方资料

- **官方入口：** https://github.com/voyager-so/physika
- **版本与范围：** v0.2.1，提交 3839fdf；引擎 MIT 或 Apache-2.0，Blender 扩展 GPL-3.0-or-later。
- **核对范围：** v0.2.1 的项目、插件、引擎、Python 文档与 SKILL 手册；核对配对基准和前端 Bake 操作的源码。
- **通读：** 已完成

## 一手资料

- [v0.2.1 发布](https://github.com/voyager-so/physika/releases/tag/v0.2.1)
- [基准协议和结果](https://github.com/voyager-so/physika/blob/v0.2.1/docs/benchmarks.md)
- [Blender 烘焙入口](https://github.com/voyager-so/physika/blob/v0.2.1/blender/physika/__init__.py#L173-L328)

## 证据边界

作者八组完成配对的刚体烘焙快 2.4–21.9 倍；最大值是 145,408 块多米诺，约 134.3 秒（3 次中位数）对 2,943.9 秒（1 次），共享 EPYC Linux 环境，计导出、求解、安装缓存，不计打开/保存和渲染。近百万块的 Blender 时间是外推，不是完成的对照。未复跑。

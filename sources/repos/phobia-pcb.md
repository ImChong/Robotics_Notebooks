# Phobia PCB — 官方设计文件 / Official PCB Design Files

- **资料类型：** 原理图、PCB 和生产资料
- **代码：** https://github.com/rombrew/phobia-pcb
- **核对版本：** main `d4303839cfc4ef5f5e31d47d91c82f87ae48427f`（2023-03-04）
- **核对范围：** 通读 README、许可证与固件侧 REV5 硬件说明；对照 KiCad 层叠、REV5A/REV5B 目录、REV5B 的原理图 PDF、BOM 与 Gerber/钻孔文件清单。
- **通读：** 已完成
- **开放范围：** PCB 仓 LICENSE 为 CC BY-SA 4.0；根目录有 KiCad 原理图和 PCB 工程；[REV5A](https://github.com/rombrew/phobia-pcb/tree/d4303839cfc4ef5f5e31d47d91c82f87ae48427f/rev5a) 与 [REV5B](https://github.com/rombrew/phobia-pcb/tree/d4303839cfc4ef5f5e31d47d91c82f87ae48427f/rev5b) 均有各自原理图、BOM 和 Gerber；REV5B 另有贴装坐标。固件见 [Phobia Motor Controller](./phobia-motor-controller.md)。

## 版本核对

- REV5B 的 BOM 列 STM32F405RG、两颗 AD8418（在线分流采样）、三颗 UCC27211A 栅极驱动、六颗 IPT010N08NM5 MOSFET；原理图两路分流电阻标注 0.5 mΩ。不要把固件 README 中通用 REV5 条目所写的 IPT007N06N 直接当作 REV5B 物料。
- 两版 Gerber ZIP 已通过压缩包完整性检查；REV5B 包有顶、底、六个内层共八个铜层以及 PTH/NPTH 钻孔文件。核对的是档案是否齐全，不是 DRC、可制造性、耐压、温升或载流验收。
- [项目 SourceForge 文件区](https://sourceforge.net/projects/phobia/files/) 也提供旧版制造归档。固件说明要求原版设计底部配隔离导热界面和铝散热件。

## 知识映射

- [Phobia 电机控制器](../../wiki/entities/phobia-motor-controller.md)（PCB 与固件共同归属）

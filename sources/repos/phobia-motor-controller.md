# Phobia Motor Controller — 官方固件与计算机验证

- **资料类型：** 官方固件、技术文档与主机仿真代码
- **代码：** https://github.com/rombrew/phobia
- **核对版本：** master `fc4c9a5abd4a4d6210d003a8b4bfb684aad5232c`（2026-07-31）
- **发布版本：** [default-511](https://github.com/rombrew/phobia/releases/tag/default-511) 是核对时 GitHub 标为 Latest 的发布版，提交 `3073cbc`；下文源码追踪与测试用的是上面的 master 快照，不是该 tag 的二进制。
- **核对范围：** 通读 README、GettingStarted、HardwareDesign、HardwareVESC、HighFrequencyInjection、IntegritySelfTest、NetworkCAN；核对板型配置、ADC 中断、FOC 核心、PWM 回调、主机 bench 与 CI 入口。
- **通读：** 已完成
- **开放范围：** 固件库以 GPLv3 标识；固件、HAL、CLI、PGUI 和 bench 源码公开，第三方组件按各自许可。原版 PCB 另见 [Phobia PCB](./phobia-pcb.md)。

## 关键一手入口

- [快速入门](https://github.com/rombrew/phobia/blob/fc4c9a5abd4a4d6210d003a8b4bfb684aad5232c/doc/GettingStarted.md) · [硬件设计](https://github.com/rombrew/phobia/blob/fc4c9a5abd4a4d6210d003a8b4bfb684aad5232c/doc/HardwareDesign.md) · [VESC 板型支持](https://github.com/rombrew/phobia/blob/fc4c9a5abd4a4d6210d003a8b4bfb684aad5232c/doc/HardwareVESC.md) · [HFI](https://github.com/rombrew/phobia/blob/fc4c9a5abd4a4d6210d003a8b4bfb684aad5232c/doc/HighFrequencyInjection.md)。
- [REV5 板型](https://github.com/rombrew/phobia/tree/fc4c9a5abd4a4d6210d003a8b4bfb684aad5232c/src/hal/hw) 给出 MCU、ADC 采样序列、电流量程换算和默认 25 kHz PWM；这不是测出的闭环带宽。
- [ADC 驱动](https://github.com/rombrew/phobia/blob/fc4c9a5abd4a4d6210d003a8b4bfb684aad5232c/src/hal/adc.c) 的 `irq_ADC` 写相电流和电压采样，再经软件 EXTI0 进入 [main.c 的 ADC_IRQ](https://github.com/rombrew/phobia/blob/fc4c9a5abd4a4d6210d003a8b4bfb684aad5232c/src/main.c)。`pm_feedback`、位置/速度/电流环、观察器与 `pm_voltage` 位于 [pm.c](https://github.com/rombrew/phobia/blob/fc4c9a5abd4a4d6210d003a8b4bfb684aad5232c/src/phobia/pm.c)，占空比通过 `proc_set_DC` 回调给 [PWM_set_DC](https://github.com/rombrew/phobia/blob/fc4c9a5abd4a4d6210d003a8b4bfb684aad5232c/src/hal/pwm.c)。
- [主机 bench](https://github.com/rombrew/phobia/tree/fc4c9a5abd4a4d6210d003a8b4bfb684aad5232c/bench) 直接编入抽象控制核心和 VSI / PMSM 数值模型。宿主机运行 `make -C bench test` 返回 0，日志包含四种内置电机模型场景。没有刷写、上电、台架测量或板级时序验证。
- [上游 CI](https://github.com/rombrew/phobia/blob/fc4c9a5abd4a4d6210d003a8b4bfb684aad5232c/.github/workflows/makefile.yml) 另列 PHOBIA_rev5、PESC_r1、MKESC_84200 交叉编译；本次未运行 MCU 交叉构建。

## 知识映射

- [Phobia 电机控制器](../../wiki/entities/phobia-motor-controller.md)（单一项目节点）

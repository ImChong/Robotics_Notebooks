# L4.1 · 只靠左脚，能停住吗？

[本集讲稿](story.py)中的蓝点 $p$ 表示压力中心。要判断能否原地停住，还要算出包含速度信息的捕获点 $\xi$。G1 镜头演示脚与地面怎样接触，数值对照来自独立的平面教学仿真。

## 从接触点到捕获点

**脚能在哪里受力？** Unitree G1 的 [左脚](https://github.com/unitreerobotics/unitree_ros/blob/daadf41ee9afce8f90fdc09a98506012691fa122/robots/g1_description/g1_29dof_rev_1_0.urdf#L193-L230)和[右脚](https://github.com/unitreerobotics/unitree_ros/blob/daadf41ee9afce8f90fdc09a98506012691fa122/robots/g1_description/g1_29dof_rev_1_0.urdf#L373-L410)各有四个球形碰撞体。[动画](g1/render.py)让脚底水平接触平地，单脚有四个几何接触点，双脚有八个。它们的凸包就是支撑多边形，侧视图中只取前后范围。几何位置无法告诉我们每个点分担了多少力。

**蓝点在哪里？** 同一水平面上，第 $i$ 个接触点的前后位置为 $x_i$，向上的支撑力为 $F_{zi}\geq 0$。总支撑力为正时，压力中心（CoP）的位置是 $p=\frac{\sum_i x_i F_{zi}}{\sum_i F_{zi}}$，必在支撑范围内。此时 CoP 与零力矩点（ZMP）重合。地面接触力对该点的力矩沿两个水平轴的分量为零，竖直分量可以不为零。腾空时分母为零，CoP 无定义。见 [Sardain 与 Bessonnet，2004，§II、§III-A 与图 1](https://doi.org/10.1109/TSMCA.2004.832811)。

**怎样减速？** 线性倒立摆模型把质量 $m$ 集中在高度恒定的质心，只考虑重力和地面力，忽略绕质心的角动量变化。取向前为正，$x$ 是质心的水平位置，$h$ 是离地高度。由 $F_x/F_z=(x-p)/h$、$F_z=mg$ 和 $F_x=ma$ 得

$$
a=\frac{g}{h}(x-p),\qquad \omega=\sqrt{\frac{g}{h}},\qquad p=x-\frac{a}{\omega^2}.
$$

向前走时，把蓝点移到质心前方就会减速。见 [Kajita 等，2003，§2.1–2.2，式 (6)–(9)](https://people.csail.mit.edu/katiebyl/kb/DW2008/papers_of_tangential_interest/kajita03.pdf#page=2)。

**能否只靠当前支撑停住？** 设质心水平速度为 $v$，瞬时捕获点为 $\xi=x+v/\omega$。对时间求导得 $\dot{\xi}=\omega(\xi-p)$。假设支撑范围保持不变，没有新扰动，且蓝点能立即移到范围内任意位置。

- 捕获点在范围内时，将 $p$ 固定在 $\xi(0)$，则 $\dot{\xi}=0$。代入运动方程得 $\dot v=-\omega v$，所以 $v(t)=v(0)e^{-\omega t}$，速度逐渐趋于零。
- 若 $\xi>p_{\max}$，即使 $p$ 取最前端，仍有 $\dot{\xi}>0$。只调脚底受力无法停住。下一步落地会改变支撑范围，需要重新判断。

推导依据为 [Englsberger 与 Ott，2012，§II-A，图 3(a) 与式 (1)–(4)](https://elib.dlr.de/79926/1/JohannesEnglsberger_HumanoidsPaper_2012.pdf#page=2)。在此恒高模型下，取时间常数 $b=1/\omega$，运动发散分量（DCM）投影到地面后与瞬时捕获点重合。三维 DCM 本身可以离开地面，见 [Englsberger 等，2013，§I 末段及 §II-A，式 (3)–(4)](https://elib.dlr.de/87255/1/IROS_2013_FinalSubmission_JEnglsberger.pdf#page=2)。

## 把画面与代码对上

[经典预览控制](https://people.csail.mit.edu/katiebyl/kb/DW2008/papers_of_tangential_interest/kajita03.pdf#page=3)根据落脚位置和时序给出未来的 ZMP 参考，再生成质心轨迹（Kajita 等，2003，§3.1–3.3，图 5、[式 (15)](https://people.csail.mit.edu/katiebyl/kb/DW2008/papers_of_tangential_interest/kajita03.pdf#page=4)）。[本集程序](../../../examples/roadmap/walk.py#L32-L43)先给出质心轨迹，反算 ZMP 参考，再用带噪声的位置和速度观测修正请求。[回放](replay.py)用仿真真值计算 $\xi$，仅供事后分析。两组都沿用预定脚步，没有执行原地停车动作。

在仓库根目录运行以下命令可复算两组结果。

~~~bash
python3 media/roadmap-motion-control-video/l41/replay.py
~~~

两组使用相同的反馈控制器和随机种子 10。[模型参数](../../../examples/roadmap/walk.py#L8-L13)取 $g=9.81$ m/s²、$h=0.80$ m，故 $\omega\approx3.50$ s⁻¹。每脚向前后各延伸 80 mm。下表位置单位均为 mm，$p$ 为限幅后的执行值。

| 仿真时刻 | 观测组 | 支撑区间 | ZMP 请求 → $p$ | $\xi$ | 核验要点 |
| --- | --- | --- | --- | --- | --- |
| 1.30 s | 延迟 | [−80, 80] | −7.86 → −7.86 | 118.61 | 超出前界 38.61 |
| 1.30 s | 修复 | [−80, 80] | 15.07 → 15.07 | 56.79 | 只靠左脚可逐渐停住 |
| 1.40 s | 延迟 | [−80, 200] | 58.10 → 58.10 | 161.07 | [右脚落地](../../../examples/roadmap/walk.py#L46-L62)，前界扩大 |
| 1.60 s | 延迟 | [−80, 200] | 197.91 → 197.91 | 205.82 | 捕获点越界，蓝点尚未触边 |
| 1.62 s | 延迟 | [−80, 200] | 210.11 → 200.00 | 206.40 | [首次限幅](../../../examples/roadmap/walk.py#L81-L98) |

[取样逻辑](../../../examples/roadmap/walk.py#L89-L98)每 20 毫秒更新一次。延迟组在 $1.00\le t<2.50$ 秒读取八拍前的观测，因此第一秒读到 0.84 秒的数据。修复组读取当前观测。两组的速度扰动都发生在 1.88 秒，晚于表中各帧。

[全程统计](../../../examples/roadmap/walk.py#L159-L179)用 251 个位置样本计算均方根误差，用 250 个控制区间计算限幅率。延迟组在第 5 秒只差 0.10 mm，但全程误差为 31.04 mm，限幅率为 16%。修复组对应为 0.03 mm、0.82 mm 和 0%。[run.py 的验收条件](../../../examples/roadmap/run.py#L20-L49)中，全程误差上限为 10 mm，限幅率上限为 5%。这些阈值仅用于本教学实验。

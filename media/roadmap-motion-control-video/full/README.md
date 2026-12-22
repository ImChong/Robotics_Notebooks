# 全栈成长主路线 · 白天与黑夜

[白天版 MP4](preview/fullstack-light.mp4) · [黑夜版 MP4](preview/fullstack-dark.mp4) · [字幕](preview/fullstack.zh.vtt) · [章节表](preview/chapters.json) · [按时间查原文和代码](preview/SOURCES.md)

“帮我把红方块放进绿框。”机器人从教室门口出发，绕过箱子，走到桌边站稳，再伸手取放。开头看见夹爪合上，红块却留在桌上。后面的每一段都沿着这件事往下讲，最后把一次成功、一次纠正后成功和一次停止尝试放在一起回放。

面向第一次学机器人的大学新生。可以直接打开视频，从图示和中文旁白学起，无需预读路线正文。开头约 38 秒解释 L 是知识章节，M 是动手练习。约 61 秒解释 T 标记验证的证据范围。三套编号各有用途，后续讲解按任务进展导航。

![同一时刻的两种画面，左侧白天、右侧黑夜。依次为教室里的任务、单脚支撑和绕开水壶的两条路线。](preview/frames.jpg)

## 怎么看

- 两版各 1 小时 10 分 25 秒，含 24 个 MP4 章节，最后两分钟按章列出资料。画面已带简体中文字幕。另附的 1,112 条 WebVTT 字幕可用于查找原句。
- 仓库提供 1600 × 900 完整评审片。制作脚本同时输出 1920 × 1080 母版。四份文件使用同一条中文旁白。宣传片的 Alnilam 男声、语气设置和读音规则沿用到本片。
- 本目录跟随[路线网页](https://imchong.github.io/Robotics_Notebooks/roadmap.html?id=roadmap-motion-control)的两套配色，保留网站原版入口。图示颜色由 [board.py](board.py) 读取[网页样式表](../../../docs/style.css)，坐标、曲线和强调项逐个绘制。
- 在本目录运行 `python3 player.py`，双击生成的 `preview/index.html` 即可离线观看。点击目录选择章节，视频下方可直达本章的任一段演示。全片共 185 段演示，展开资料区可查该章来源和配套练习编号。切换白天与黑夜时保留播放位置、倍速和暂停状态。把页面和两份同名 MP4 放在一起即可复制到其他设备。

| 起点 | 任务进展 | 连起来看的演示 |
| --- | --- | --- |
| 00:00:00 | 认清任务 | 抓空、看结果再纠正、在教室里定位与选路 |
| 00:04:26 | 伸手对准 | 统一方向和距离，从关节转动讲到托住物体和修正偏差 |
| 00:17:24 | 迈步站稳 | 抬脚、减速、摆臂、更新计划，以及站稳与伸手的取舍 |
| 00:32:08 | 学习动作 | 给行走动作打分，照着示范学，检查脚底打滑和观测延迟 |
| 00:46:58 | 看懂指令 | 相机标定、红蓝方块与文字对应、绕开水壶、边看边抓 |
| 00:59:36 | 检查结果 | 先预测再验证，跟踪指令时刻，检查夹爪与红块的实际状态 |
| 01:06:06 | 串起全程 | 复用同一次步行仿真的位置记录，演示三种取放结果 |
| 01:08:25 | 片尾资料 | 12 页逐章列出原始论文、官方文档、模型及可复算程序 |

机械臂镜头使用 [AgileX PiPER](https://github.com/agilexrobotics/Piper_ros/tree/f2ec6a67e1f404bcb478529e89861ccdf43fa298/src/piper_description) 的关节链与网格。足底接触镜头使用 [Unitree G1](../l41/g1/README.md) 的模型与碰撞几何。两者都由 Blender 根据 URDF 绘制。镜头中的姿势用于讲解几何关系。步行与取放数值来自[教学程序](../../../examples/roadmap/README.md)，论文数据和教学算例在对应章节分别标明。请勿把示意动作直接发给实机。

## 验收

以下命令均在本目录执行。验收已提交的片子只需 Python 3.10 及以上、FFmpeg 和 ffprobe，无需联网或调用合成服务。

```sh
python3 verify_full.py --decode
```

逐句比对时间码与讲稿，核对章节名、关键帧、画面时间戳和音轨摘要，完整解码两版并测量综合响度与真峰值。时间表中的 `fps: 25` 表示每秒 25 个时间单位，例如 `start / 25` 为该章起始秒数。视频采用可变帧率，静止画面持续到下一次更新。

## 重制

1. [章节脚本](chapters/)包含屏幕内容、讲稿与引用。每行以竖线分隔显示稿和读音稿，无分隔符时两者相同。第 9 章沿用 [G1 接触几何](../l41/g1/README.md)，单独录制讲稿。示例设定慢走每秒 14 厘米、快走每秒 42 厘米，使用仓库模型的高度和支撑范围计算捕获点。[较长的推导与误差回放](../l41/README.md)保留供深入学习。
2. 制作环境用 Linux、FFmpeg（含 libx264）、curl、Blender 5.3.1、Fontconfig、Cairo、Noto Sans CJK SC 和 DejaVu Sans。Geist 与 Geist Mono 读取仓库内的字体。先按 [G1 说明](../l41/g1/README.md)渲染两个机位，再回到本目录运行以下命令。模型和中间文件保存在本地缓存目录。
3. `narrate.py` 会调用 Google Cloud **计费服务**，使用应用默认凭据和环境变量 `GOOGLE_CLOUD_PROJECT`。同一幕只合成一次供两个主题复用。已有录音缓存时可跳过此步。其他命令均不会调用付费语音服务。重新合成时语速和时长可能变化，需要重建时间线并复核发音。

```sh
python3 -m pip install numpy pycairo Pillow fonttools brotli av google-genai faster-whisper edge-tts
python3 -c 'from faster_whisper.utils import download_model; download_model("small")'
python3 fetch.py
blender --background --factory-startup --python-exit-code 1 --python piper.py
python3 narrate.py
python3 align.py
python3 cut.py
python3 film.py
for mode in light dark; do
  python3 encode.py "$mode"
  python3 encode.py "$mode" --join
  python3 review.py "$mode"
done
python3 verify_full.py --master --decode
python3 verify_full.py --decode
python3 player.py out
python3 player.py
```

`film.py` 输出逐幕检查图，可指定章节，例如 `python3 film.py 5 9 21`。只改这几章画面时，分别执行 `python3 encode.py light 5 9 21` 和对应的 dark 命令，再为每个主题执行合片、评审版转码与验收。改变文字断句或幕的顺序后，先清除对应幕的对齐缓存，再执行对齐和剪辑。

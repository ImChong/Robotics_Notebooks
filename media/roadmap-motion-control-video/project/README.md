# 停得很准，为什么没通过？

[7 章项目导读](../../../roadmap/motion-control.md#project-video)从一条失败记录讲起。先查数据的采样时间，再用同一组条件复测。总长约 2 分 50 秒，画面含简体中文字幕，另有 [WebVTT 字幕](../../../docs/assets/video/roadmap-project-guide.vtt)。需要逐层推导时，可[回看原版 24 章](../../../roadmap/motion-control.md#roadmap-video)。

## 复查数据

- [平面步行](../../../examples/roadmap/run.py)使用种子 10 的反馈控制器。看 `out/run/steps.csv`，分别计算旧观测和修复后全程的质心位置均方根误差。旧观测的末位置误差为 0.10 mm，全程误差为 31.04 mm，超过 10 mm 门槛。修复后全程误差降至 0.82 mm。图中曲线直接取自这次复跑。
- [系统辨识](../../../examples/roadmap/identify.py)在 `out/identify/summary.json` 中分别报告拟合、整条留出轨迹和换负载时的角速度误差。换负载后，拟合模型的误差高于标称模型。两组实验都是教学仿真，不能用来判断实机表现。
- [讲稿](story.json)的 `voice` 是字幕，`spoken` 仅用于调整合成读音。[画面模板](frame.html)按讲稿逐步显示数据和判断依据。

## 本地生成

在仓库根目录运行。需要 Python 3.12、FFmpeg（含 libx264）、Chromium 和 Noto Sans CJK SC。使用 [MeloTTS](https://github.com/myshell-ai/MeloTTS) 的中英单人声模型，由 sherpa-onnx 本地合成普通话。模型和环境放在仓库外。

```bash
python3 -m venv /tmp/roadmap-video-env
. /tmp/roadmap-video-env/bin/activate
python3 -m pip install numpy==2.5.5 soundfile==0.14.0 sherpa-onnx==2.0.4 playwright==1.66.1
curl -fL https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-melo-tts-zh_en.tar.bz2 -o /tmp/roadmap-voice.tar.bz2
echo '826530766943389dad1512371db97997f51676922039268178105d79b5db8217  /tmp/roadmap-voice.tar.bz2' | sha256sum -c -
tar -xjf /tmp/roadmap-voice.tar.bz2 -C /tmp
python3 media/roadmap-motion-control-video/project/build.py --model /tmp/vits-melo-tts-zh_en --chrome /usr/bin/chromium
```

[构建脚本](build.py)以 25 帧每秒对齐音频、字幕和内嵌章节，输出到本目录的 `out/`。只试听可加 `--audio-only`。同一句会复用缓存的 WAV，换模型或语速时先移走 `out/`。

重新配音可能改变时长。用 `ffprobe -v error -show_chapters out/roadmap-project-guide.mp4` 读取各章的 `start_time`，一并更新主路线的 `#t=` 秒数、显示时间和总时长。只把同名 MP4、JPG、VTT 放入 `docs/assets/video/`，在仓库根目录运行 `python3 -m pytest --no-cov tests/test_roadmap_video.py` 复核。

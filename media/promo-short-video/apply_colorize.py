"""参考 vibe-motion/skills/colorize 的视觉设计，为第 1 幕开场 3D 地形视频生成
「冷调黑白旋焦 -> 从左向右彩色扫入 + 柔光回正」的开场觉醒片段（纯 numpy + PIL + ffmpeg）。

运行方式：
    python3 apply_colorize.py
"""
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
CAPTURES = HERE / "out" / "captures"
SRC_MP4 = CAPTURES / "graph_3d_spin.mp4"
OUT_MP4 = CAPTURES / "graph_3d_hook_colorized.mp4"

FPS = 30
START_SEC = 1.8
DURATION_SEC = 7.6
REVEAL_SEC = 2.35


def smoothstep(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray | float:
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def probe_wh(video_path: Path) -> tuple[int, int]:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", str(video_path)],
        text=True,
    )
    st = json.loads(out)["streams"][0]
    return int(st["width"]), int(st["height"])


def spin_blur(img_rgb: np.ndarray, angle_rad: float, samples: int = 7) -> np.ndarray:
    """围绕画面中心的径向旋焦模糊，中心相对清晰、外缘旋转拖影。"""
    if abs(angle_rad) < 1e-4:
        return img_rgb
    pil_src = Image.fromarray(img_rgb)
    acc = img_rgb.astype(np.float32)
    half = samples // 2
    count = 1.0
    for k in range(-half, half + 1):
        if k == 0:
            continue
        deg = float(np.degrees(angle_rad * (k / max(1, half))))
        resample_bilinear = getattr(Image, "Resampling", Image).BILINEAR
        rot = pil_src.rotate(deg, resample=resample_bilinear)
        acc += np.asarray(rot, dtype=np.float32)
        count += 1.0
    return np.clip(acc / count, 0, 255).astype(np.uint8)


def horiz_motion_blur(img_rgb: np.ndarray, px_radius: float) -> np.ndarray:
    r = int(round(px_radius))
    if r <= 1:
        return img_rgb
    acc = img_rgb.astype(np.float32)
    count = 1.0
    for dx in range(-r, r + 1, 2):
        if dx == 0:
            continue
        acc += np.roll(img_rgb, shift=dx, axis=1).astype(np.float32)
        count += 1.0
    return np.clip(acc / count, 0, 255).astype(np.uint8)


def main() -> None:
    w, h = probe_wh(SRC_MP4)
    frame_bytes = w * h * 3
    total_frames = int(round(DURATION_SEC * FPS))

    dec = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-ss",
            str(START_SEC),
            "-i",
            str(SRC_MP4),
            "-t",
            str(DURATION_SEC),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        stdout=subprocess.PIPE,
    )

    enc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-movflags",
            "+faststart",
            str(OUT_MP4),
        ],
        stdin=subprocess.PIPE,
    )

    u = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    r = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2)
    sweep_field = 0.78 * u + 0.14 * (v - 0.5) + 0.18 * r

    assert dec.stdout is not None and enc.stdin is not None
    last_frame = None
    for i in range(total_frames):
        raw = dec.stdout.read(frame_bytes)
        if len(raw) < frame_bytes:
            if last_frame is None:
                raise RuntimeError("Empty decoded stream")
            frame = last_frame.copy()
        else:
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3))
            last_frame = frame

        t = i / FPS
        if t <= REVEAL_SEC + 0.35:
            p = min(1.0, t / REVEAL_SEC)
            # 1) 高对比冷调黑白底图（RGB）
            f32 = frame.astype(np.float32) / 255.0
            gray = 0.299 * f32[..., 0] + 0.587 * f32[..., 1] + 0.114 * f32[..., 2]
            gray_contrast = np.clip((gray - 0.5) * 1.18 + 0.48, 0.0, 1.0)
            mono_rgb = np.stack(
                [
                    np.clip(gray_contrast * 0.94, 0.0, 1.0),
                    np.clip(gray_contrast * 1.01, 0.0, 1.0),
                    np.clip(gray_contrast * 1.08, 0.0, 1.0),
                ],
                axis=-1,
            )

            # 2) 左->右斜向扫入彩色
            sweep_p = float(smoothstep(0.14, 0.96, p))
            front = -0.15 + sweep_p * 1.38
            edge = 0.22
            color_mask = 1.0 - smoothstep(front - edge, front + edge, sweep_field)
            color_mask = color_mask[..., None].astype(np.float32)

            mixed = np.clip((mono_rgb * (1.0 - color_mask) + f32 * color_mask) * 255.0, 0, 255).astype(np.uint8)

            # 3) 径向旋焦 + 水平动感模糊衰减回正
            decay = float((1.0 - smoothstep(0.08, 0.95, p)) ** 1.35)
            if decay > 0.01:
                spun = spin_blur(mixed, angle_rad=0.068 * decay, samples=7)
                blurred = horiz_motion_blur(spun, px_radius=12.0 * decay)
            else:
                blurred = mixed

            # 4) 丁达尔扫光柔辉
            bloom_strength = 0.20 + 0.36 * float(np.sin(min(1.0, p) * np.pi))
            glow_img = Image.fromarray(blurred).filter(ImageFilter.GaussianBlur(radius=10))
            glow = np.asarray(glow_img, dtype=np.float32) / 255.0
            base_f = blurred.astype(np.float32) / 255.0
            screen_glow = 1.0 - (1.0 - base_f) * (1.0 - glow * bloom_strength)
            out_frame = np.clip(screen_glow * 255.0, 0, 255).astype(np.uint8)
        else:
            out_frame = frame

        enc.stdin.write(out_frame.tobytes())

    dec.stdout.close()
    dec.wait()
    enc.stdin.close()
    rc = enc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg encoder exited with {rc}")

    for ts, tag in [(0.3, "0.3s"), (1.2, "1.2s"), (2.6, "2.6s")]:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-ss",
                str(ts),
                "-i",
                str(OUT_MP4),
                "-frames:v",
                "1",
                str(CAPTURES / f"hook_colorize_{tag}.png"),
            ],
            check=True,
        )
    print("Generated colorize hook clip:", OUT_MP4)


if __name__ == "__main__":
    main()

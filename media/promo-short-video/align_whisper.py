"""基于本地缓存 faster-whisper 对单幕语音 WAV 提取词级时间戳并单调对齐到逐字分句。

运行方式（使用预装 faster-whisper 环境）：
    /home/chong/.cache/explainer-video/venv/bin/python align_whisper.py --input req.json --output res.json
"""
import argparse
import difflib
import json
import re
import wave
from pathlib import Path

from faster_whisper import WhisperModel

NORM_CHAR_RE = re.compile(r"[0-9A-Za-z\u4e00-\u9fff]")

# 常见繁转简补充映射，防止 Whisper 偶发输出繁体导致字符匹配漏锚
_TRAD_MAP = {
    "學": "学", "機": "机", "卻": "却", "該": "该", "動": "动", "強": "强", "習": "习", "還": "还",
    "衝": "冲", "與": "与", "開": "开", "識": "识", "庫": "库", "節": "节", "點": "点", "條": "条",
    "鏈": "链", "帶": "带", "讀": "读", "麼": "么", "進": "进", "頁": "页", "檢": "检", "輸": "输",
    "詞": "词", "對": "对", "離": "离", "線": "线", "級": "级", "綜": "综", "論": "论", "篩": "筛",
    "選": "选", "問": "问", "題": "题", "顯": "显", "錄": "录", "鍵": "键", "達": "达", "來": "来",
    "圖": "图", "譜": "谱", "區": "区", "顏": "颜", "側": "侧", "欄": "栏", "鄰": "邻", "頂": "顶",
    "換": "换", "處": "处", "轉": "转", "滾": "滚", "輪": "轮", "從": "从", "棧": "栈", "裡": "里",
    "齊": "齐", "構": "构", "運": "运", "時": "时", "驗": "验", "採": "采", "協": "协", "議": "议",
    "費": "费", "網": "网", "續": "续", "歡": "欢", "這": "这", "個": "个", "為": "为", "關": "关",
    "聯": "联", "統": "统", "實": "实", "際": "际", "數": "数", "據": "据", "練": "练", "標": "标",
    "語": "语", "體": "体", "係": "系", "總": "总",
}
TRAD_TO_SIMP = str.maketrans(_TRAD_MAP)


def norm_text(text: str) -> str:
    t = text.translate(TRAD_TO_SIMP)
    return "".join(NORM_CHAR_RE.findall(t)).lower()


def probe_wav_duration(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def align_scene(model: WhisperModel, item: dict) -> dict:
    wav_path = Path(item["wav_path"])
    clauses = item["clauses"]
    speech_start = float(item["speech_start"])
    scene_start = float(item["scene_start"])
    wav_dur = probe_wav_duration(wav_path)

    # Whisper 使用逐字可读中文 prompt 引导识别，提高数字和英文术语准确度
    prompt_text = "，".join(c["display"] for c in clauses)
    segments_gen, _ = model.transcribe(
        str(wav_path),
        language="zh",
        initial_prompt=prompt_text,
        word_timestamps=True,
        vad_filter=False,
        condition_on_previous_text=False,
        beam_size=5,
    )
    segments = list(segments_gen)
    recognized_text = "".join(seg.text for seg in segments).strip()

    asr_chars: list[tuple[str, float, float]] = []
    words_out: list[dict] = []
    for seg in segments:
        seg_words = getattr(seg, "words", None) or []
        if not seg_words:
            nc = norm_text(seg.text)
            if not nc:
                continue
            s_t = max(0.0, float(seg.start))
            e_t = max(s_t + 0.05, float(seg.end))
            for k, ch in enumerate(nc):
                asr_chars.append(
                    (ch, s_t + (e_t - s_t) * (k / len(nc)), s_t + (e_t - s_t) * ((k + 1) / len(nc)))
                )
            continue
        for w in seg_words:
            w_s = max(0.0, float(w.start))
            w_e = max(w_s + 0.03, float(w.end))
            words_out.append({"start": round(w_s, 3), "end": round(w_e, 3), "text": w.word})
            nc = norm_text(w.word)
            if not nc:
                continue
            for k, ch in enumerate(nc):
                asr_chars.append(
                    (ch, w_s + (w_e - w_s) * (k / len(nc)), w_s + (w_e - w_s) * ((k + 1) / len(nc)))
                )

    # 用 speak 的正规化字符串做序列比对（如“八千七百多个”与 Whisper 可能的汉字输出高度一致）
    ref_clause_norms = []
    for c in clauses:
        # Gemini 可能被听写成阿拉伯数字或汉字数字，优先比对 display，再备用 speak
        # 实际上 display 更贴近 Whisper initial_prompt（因 prompt 也是 display！）
        ref_clause_norms.append(norm_text(c["display"]))

    ref_str = "".join(ref_clause_norms)
    asr_str = "".join(x[0] for x in asr_chars)

    sm = difflib.SequenceMatcher(None, ref_str, asr_str, autojunk=False)
    match_ratio = round(sm.ratio(), 4)
    n_ref = len(ref_str)

    c_starts: list[float | None] = [None] * n_ref
    c_ends: list[float | None] = [None] * n_ref
    for block in sm.get_matching_blocks():
        for k in range(block.size):
            ri = block.a + k
            ai = block.b + k
            c_starts[ri] = asr_chars[ai][1]
            c_ends[ri] = asr_chars[ai][2]

    # 对零星未命中字符做单调锚点线性插值
    known = [i for i in range(n_ref) if c_starts[i] is not None]
    if not known:
        # 极端兜底：均匀分布到整个有效语音区间
        for i in range(n_ref):
            c_starts[i] = wav_dur * (i / max(1, n_ref))
            c_ends[i] = wav_dur * ((i + 1) / max(1, n_ref))
    else:
        first = known[0]
        first_t = c_starts[first] or 0.0
        if first > 0:
            lead_start = max(0.0, first_t - first * 0.16)
            for i in range(first):
                c_starts[i] = lead_start + (first_t - lead_start) * (i / first)
                c_ends[i] = lead_start + (first_t - lead_start) * ((i + 1) / first)

        for idx_k in range(len(known) - 1):
            a_i = known[idx_k]
            b_i = known[idx_k + 1]
            if b_i - a_i > 1:
                t_a = c_ends[a_i] or c_starts[a_i] or 0.0
                t_b = c_starts[b_i] or t_a
                if t_b < t_a:
                    t_b = t_a
                span = b_i - a_i
                for step in range(1, span):
                    ri = a_i + step
                    c_starts[ri] = t_a + (t_b - t_a) * ((step - 1) / (span - 1))
                    c_ends[ri] = t_a + (t_b - t_a) * (step / (span - 1))

        last = known[-1]
        last_t = c_ends[last] or c_starts[last] or wav_dur
        if last < n_ref - 1:
            rem = n_ref - 1 - last
            tail_end = min(wav_dur, last_t + max(0.2, rem * 0.18))
            for step in range(1, rem + 1):
                ri = last + step
                c_starts[ri] = last_t + (tail_end - last_t) * ((step - 1) / rem)
                c_ends[ri] = last_t + (tail_end - last_t) * (step / rem)

    # 汇总每个分句绝对时间戳 + 提取 marker
    raw_items: list[dict] = []
    markers_rel: dict[str, float] = {}
    pos = 0
    for c, cn in zip(clauses, ref_clause_norms):
        if not cn:
            continue
        end_pos = pos + len(cn)
        rel_s = max(0.0, float(c_starts[pos] or 0.0))
        rel_e = min(wav_dur, float(c_ends[end_pos - 1] or wav_dur))
        if rel_e <= rel_s:
            rel_e = min(wav_dur, rel_s + 0.12)
        abs_s = speech_start + rel_s
        abs_e = speech_start + rel_e
        if c.get("marker"):
            markers_rel[c["marker"]] = round(abs_s - scene_start, 3)
        raw_items.append({"start": abs_s, "end": abs_e, "text": c["display"]})
        pos = end_pos

    # 短停顿平滑（<=0.35s 延展到下句前 5ms），严格保持单调不重叠
    aligned: list[dict] = []
    for idx, sub in enumerate(raw_items):
        s_t = sub["start"]
        e_t = sub["end"]
        if idx > 0 and s_t < aligned[-1]["end"]:
            s_t = aligned[-1]["end"]
        if idx < len(raw_items) - 1:
            next_s = raw_items[idx + 1]["start"]
            gap = next_s - e_t
            if 0 < gap <= 0.35:
                e_t = min(e_t + 0.14, next_s - 0.005)
            elif gap < 0:
                e_t = max(s_t + 0.05, next_s)
        s_r = round(s_t, 3)
        e_r = round(max(s_r + 0.05, e_t), 3)
        if idx > 0 and s_r < aligned[-1]["end"]:
            s_r = aligned[-1]["end"]
            e_r = round(max(s_r + 0.05, e_r), 3)
        aligned.append({"start": s_r, "end": e_r, "text": sub["text"]})

    for idx in range(len(aligned) - 1):
        if aligned[idx]["end"] > aligned[idx + 1]["start"]:
            aligned[idx]["end"] = aligned[idx + 1]["start"]

    return {
        "id": item["id"],
        "wav_duration": round(wav_dur, 4),
        "match_ratio": match_ratio,
        "recognized_text": recognized_text,
        "words_count": len(words_out),
        "markers": markers_rel,
        "subtitles": aligned,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    req = json.loads(Path(args.input).read_text(encoding="utf-8"))
    model = WhisperModel("medium", device="cpu", compute_type="int8", local_files_only=True)
    results = [align_scene(model, item) for item in req["scenes"]]
    Path(args.output).write_text(json.dumps({"scenes": results}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

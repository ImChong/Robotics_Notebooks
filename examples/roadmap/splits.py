"""在训练前检查源轨迹、派生样本和留出分组。只使用 Python 标准库。"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

SPLITS = ("train", "val", "test")
GROUPS = ("scene_id", "object_id")
FIELDS = ("sample_id", "parent_id", "source_id", "split", *GROUPS)


def check(path: Path, isolate=(), frozen: Path | None = None) -> Counter:
    """Follow the parent chain even if children precede their parents in the file."""
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        if len(set(header)) != len(header) or not set(FIELDS) <= set(header):
            raise ValueError(f"表头重复或缺列，必填列为 {', '.join(FIELDS)}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"第 {reader.line_num} 行列数不匹配")
            row = {k: row[k].strip() for k in FIELDS}
            key = row["sample_id"]
            if not key or not row["source_id"] or row["split"] not in SPLITS:
                raise ValueError(f"第 {reader.line_num} 行样本、来源或集合无效")
            if key in rows:
                raise ValueError(f"样本编号重复 {key}")
            rows[key] = row
    if not rows:
        raise ValueError("清单为空")

    if frozen is not None:
        expected = json.loads(frozen.read_text(encoding="utf-8"))
        if (
            not isinstance(expected, dict)
            or not expected
            or any(not name.strip() or split not in SPLITS for name, split in expected.items())
        ):
            raise ValueError("冻结清单应为从源编号到 train、val 或 test 的 JSON 对象")
        actual = {k: r["split"] for k, r in rows.items() if not r["parent_id"]}
        if expected.keys() != actual.keys():
            raise ValueError(f"源轨迹增删 {sorted(expected.keys() ^ actual.keys())}")
        for key, split in expected.items():
            if actual[key] != split:
                raise ValueError(f"{key} 冻结在 {split}，当前为 {actual[key]}")

    # Resolve each chain once. A new source label on a copy must not evade the check.
    roots = {}
    counts = Counter()
    groups = {}
    for key, row in rows.items():
        node, chain = key, set()
        while node not in roots:
            if node in chain:
                raise ValueError(f"{key} 父链成环，重复经过 {node}")
            if node not in rows:
                raise ValueError(f"{key} 缺少父样本 {node}")
            chain.add(node)
            if not rows[node]["parent_id"]:
                break
            node = rows[node]["parent_id"]
        source = roots.get(node, node)
        for child in chain:
            roots[child] = source
        original = rows[source]
        split = row["split"]
        if row["source_id"] != source or split != original["split"]:
            raise ValueError(
                f"{key} 声明 {row['source_id']}/{split}，实际来源 {source}/{original['split']}"
            )
        if key == source:
            counts[split] += 1
        for field in isolate:
            val = row[field]
            if not val or val != original[field]:
                raise ValueError(f"{key} 缺失或改变了源轨迹 {source} 的 {field}")
            prev = groups.setdefault((field, val), split)
            if prev != split:
                raise ValueError(f"{key} 的 {field}={val} 跨集合 {prev}/{split}")
    return counts


def demo(out: Path) -> None:
    """Generate three toy position sequences, two variants each, and one bad split."""
    out.mkdir(parents=True, exist_ok=True)
    groups = {f"run-{i}": split for i, split in enumerate(SPLITS)}
    (out / "frozen.json").write_text(json.dumps(groups, indent=2) + "\n", encoding="utf-8")
    rows, samples = [], {}
    for i, (source, split) in enumerate(groups.items()):
        for suffix, offset in (("", 0), ("-a", 0.001), ("-b", -0.001)):
            key = source + suffix
            rows.append([key, source if suffix else "", source, split, f"room-{i}", f"part-{i}"])
            samples[key] = [round(x + i * 0.1 + offset, 4) for x in (0, 0.03, 0.05, 0.06)]
    (out / "positions_m.json").write_text(json.dumps(samples, indent=2) + "\n", encoding="utf-8")
    for name in ("manifest.csv", "leak.csv"):
        if name == "leak.csv":
            rows[1][3] = "test"
        with (out / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("manifest", nargs="?", type=Path)
    sources.add_argument("--demo", type=Path, metavar="DIR", help="在指定目录生成演示数据")
    parser.add_argument("--isolate", nargs="+", choices=GROUPS, default=[])
    parser.add_argument("--frozen", type=Path, help="扩增前冻结的源编号到集合的 JSON 映射")
    args = parser.parse_args()
    if args.demo and (args.isolate or args.frozen):
        parser.error("--demo 只生成示例，请在检查清单时指定 --isolate 或 --frozen")
    try:
        if args.demo:
            demo(args.demo)
            print(f"示例已写入 {args.demo}")
            return
        counts = check(args.manifest, args.isolate, args.frozen)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    print("检查通过，源轨迹数", " ".join(f"{s}={counts[s]}" for s in SPLITS))


if __name__ == "__main__":
    main()

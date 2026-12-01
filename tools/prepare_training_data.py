"""Map a licensed YOLO source dataset into task-specific labels with leakage audit.

Drop irrelevant classes, keep truly empty-label negatives, dedupe exact image
content across splits.  Does not hallucinate labels, OCR strings or synthetic
license numbers.  Some sources may lack test; you must curate a held-out test.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

ALIASES = {
    "headwear": {
        "helmet":"helmet", "with_helmet":"helmet", "no_helmet":"no_helmet",
        "without_helmet":"no_helmet", "cap":"sun_hat", "hat":"sun_hat",
        "sun_hat":"sun_hat", "ordinary_hat":"sun_hat", "cap_hat":"sun_hat",
    },
    "phone": {
        "rider_using_phone":"phone_use", "bike_rider_using_mobile":"phone_use",
        "rider_using_mobile":"phone_use", "phone_usage":"phone_use",
        "mobileusage":"phone_use", "bike_rider_riderusingmobile":"phone_use",
    },
    "plate": {"license_plate":"license_plate", "licenseplate":"license_plate",
              "licence_plate":"license_plate", "plate":"license_plate", "number_plate":"license_plate"},
}
CLASSES = {"headwear": ["helmet", "sun_hat", "no_helmet"],
           "phone": ["phone_use"], "plate": ["license_plate"]}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def normalize(name):
    import re
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", str(name).lower())).strip("_")


def prepare(source: Path, dest: Path, task: str):
    import yaml
    data = source / "data.yaml"
    if not data.exists():
        raise FileNotFoundError(f"Cannot find Roboflow data.yaml: {data}")
    doc = yaml.safe_load(data.read_text(encoding="utf-8"))
    names = doc.get("names")
    if isinstance(names, dict):
        names = [names.get(i, names.get(str(i))) for i in range(len(names))]
    if not isinstance(names, list):
        raise ValueError("Invalid names in data.yaml")
    remap = {idx: CLASSES[task].index(ALIASES[task][normalize(name)])
             for idx, name in enumerate(names) if normalize(name) in ALIASES[task]}
    if not remap:
        raise ValueError(f"Dataset {source} has no relevant labels for {task}: {names}")
    existing = {}
    stats = {}
    dest.mkdir(parents=True, exist_ok=True)
    for split, folders in [("train", ["train"]), ("val", ["valid", "val"]), ("test", ["test"])]:
        original = next((source / folder for folder in folders if (source / folder / "images").is_dir()), None)
        if original is None:
            stats[split] = {"images": 0, "instances": {}, "duplicates_skipped": 0}
            continue
        out_i = dest / "images" / split
        out_l = dest / "labels" / split
        out_i.mkdir(parents=True, exist_ok=True)
        out_l.mkdir(parents=True, exist_ok=True)
        counts = Counter()
        duplicates = 0
        for path in sorted((original / "images").rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
                continue
            raw = path.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            if sha in existing:
                duplicates += 1
                continue  # no image reused between train/validation/test
            existing[sha] = split
            # Hash-based filenames prevent duplicate source basenames and leakage.
            dest_stem = sha[:20]
            shutil.copy2(path, out_i / (dest_stem + path.suffix.lower()))
            original_label = (original / "labels" / path.relative_to(original / "images")).with_suffix(".txt")
            lines = []
            if original_label.exists():
                for raw_line in original_label.read_text(encoding="utf-8-sig").splitlines():
                    vals = raw_line.split()
                    if len(vals) != 5:
                        continue
                    try:
                        class_id = int(vals[0]); coords = list(map(float, vals[1:]))
                    except ValueError:
                        continue
                    if (class_id not in remap or not all(0 <= v <= 1 for v in coords)
                            or coords[2] <= 0 or coords[3] <= 0):
                        continue
                    cls = remap[class_id]
                    counts[CLASSES[task][cls]] += 1
                    lines.append(" ".join([str(cls)] + [str(x) for x in coords]))
            # Images with irrelevant annotations become negatives, not positive samples.
            (out_l / f"{dest_stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        stats[split] = {"images": len(list(out_i.iterdir())), "instances": dict(counts), "duplicates_skipped": duplicates}
    spec = {"path": str(dest.resolve()), "train": "images/train", "val": "images/val",
            "names": {i:n for i,n in enumerate(CLASSES[task])}}
    if (dest / "images" / "test").is_dir() and any((dest / "images" / "test").iterdir()):
        spec["test"] = "images/test"
    (dest / "data.yaml").write_text(yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8")
    report = {"task": task, "source": str(source.resolve()), "labels_source": names,
              "labels_target": CLASSES[task], "mapping": remap, "statistics": stats,
              "must_validate_manually": "Review domain, visual annotations, class balance, dataset splits, license; test split must be independent."}
    (dest / "AUDIT.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--task", choices=[*CLASSES], required=True)
    args = ap.parse_args(argv)
    print(json.dumps(prepare(args.source, args.out, args.task), ensure_ascii=False, indent=2))

if __name__ == '__main__': main()

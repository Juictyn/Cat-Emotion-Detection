"""Incrementally crop whole cats. Run from project root: python -m scripts.crop_cats"""

import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def crop(image, model, cat, args):
    result = model.predict(image, classes=[cat], conf=args.conf, imgsz=640, verbose=False)[0]
    boxes = result.boxes.cpu()
    if not len(boxes):
        return image, ("fallback", 0, "", "")
    index = int(boxes.xywh[:, 2:].prod(dim=1).argmax())
    x, y, right, bottom = boxes.xyxy[index].tolist()
    dx, dy = (right - x) * args.pad, (bottom - y) * args.pad
    rect = (max(0, math.floor(x - dx)), max(0, math.floor(y - dy)),
            min(image.width, math.ceil(right + dx)), min(image.height, math.ceil(bottom + dy)))
    return image.crop(rect), ("cropped", len(boxes), round(float(boxes.conf[index]), 4), str(rect))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("CatEmotions"))
    parser.add_argument("--output", type=Path, default=Path("CatEmotionsBody"))
    parser.add_argument("--weights", type=Path, default=Path("weights/yolo11n.pt"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--pad", type=float, default=0.10, help="Extra fraction on each side")
    args = parser.parse_args()
    src, dst = args.data.resolve(), args.output.resolve()
    if src.is_relative_to(dst) or dst.is_relative_to(src) or not (src / "train").is_dir():
        parser.error("Use separate folders and a source containing train/")
    if not 0 < args.conf <= 1 or not 0 <= args.pad <= 1:
        parser.error("Invalid confidence or padding")
    files = [p for split in ("train", "valid", "test") for p in sorted((src / split).rglob("*"))
             if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}]
    if not files:
        parser.error("No input images")
    dst.mkdir(parents=True, exist_ok=True)
    report = dst / "crops.csv"
    journal = dst / "pending.jsonl"
    old = {}
    if report.exists():
        with report.open(encoding="utf-8-sig", newline="") as handle:
            old = {row["source"]: row for row in csv.DictReader(handle)}
    elif not journal.exists() and any(dst.iterdir()):
        parser.error("Choose an empty output directory")
    if journal.exists():
        for line in journal.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            target = dst / (row["source"] + ".png")
            if target.is_file() and digest(target) == row["output_hash"]:
                old[row["source"]] = row
    settings = f"v1:{digest(args.weights)}:{args.conf}:{args.pad}"
    fields = ["source", "input_hash", "settings", "status", "cats", "confidence", "crop_xyxy", "output_hash"]
    model = None
    rows = []
    counts = Counter()
    for i, path in enumerate(files, 1):
        key = path.relative_to(src).as_posix()
        target = dst / (key + ".png")
        previous = old.pop(key, None)
        fingerprint = digest(path)
        if target.exists():
            if not previous or digest(target) != previous["output_hash"]:
                raise RuntimeError(f"Unexpected or manually edited output: {target}")
            if previous["input_hash"] == fingerprint and previous["settings"] == settings:
                rows.append(previous)
                counts["unchanged"] += 1
                continue
        if model is None:
            os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".venv/yolo").resolve()))
            from ultralytics import YOLO
            model = YOLO(str(args.weights))
            cat = next(k for k, name in model.names.items() if name == "cat")
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        result, info = crop(image, model, cat, args)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(".png.tmp")
        result.save(temp, format="PNG", compress_level=1)
        row = dict(zip(fields, [key, fingerprint, settings, *info, digest(temp)]))
        with journal.open("a", encoding="utf-8") as handle:
            print(json.dumps(row), file=handle)
        temp.replace(target)
        rows.append(row)
        counts[info[0]] += 1
        if i % 100 == 0:
            print(i, len(files), counts, flush=True)
    # Remove only unchanged generated copies whose originals disappeared.
    for key, previous in old.items():
        target = dst / (key + ".png")
        if target.resolve().is_relative_to(dst) and target.is_file() and digest(target) == previous["output_hash"]:
            target.unlink()
            counts["removed"] += 1
    with report.with_suffix(".tmp").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    report.with_suffix(".tmp").replace(report)
    journal.unlink(missing_ok=True)
    print(len(rows), counts, report)


if __name__ == "__main__":
    main()

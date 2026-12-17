"""Independent sampling from test videos. No model, alignments or transcripts during selection."""
import argparse
import csv
import hashlib
import json
import random
import string
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "cache/blind_frames"
VIDEOS = ROOT / "data/continious-Fingerspelling-dataset/videos"
VALID = set(string.ascii_uppercase + "?-")


def prepare(seed, count):
    groups = {}
    other = set()
    with (ROOT / "cache/final_split.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            uid = row["uid"]
            source = uid.rsplit("_seg", 1)[0]
            if row["split"] == "test":
                groups.setdefault(source, []).append(uid)
            else:
                other.add(source)
    if other.intersection(groups):
        raise ValueError("Source overlap across splits")
    rng = random.Random(seed)
    if not 1 <= count <= len(groups):
        raise ValueError(f"Select 1 to {len(groups)} sources")
    picks = []
    for source in rng.sample(sorted(groups), count):
        uid = rng.choice(sorted(groups[source]))
        video = cv2.VideoCapture(str(VIDEOS / (uid + ".mp4")))
        try:
            n = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
            if n <= 0:
                raise ValueError(uid)
            index = rng.randrange(n)
            for _ in range(index):
                if not video.grab():
                    raise ValueError(uid)
            ok, image = video.read()
            if not ok:
                raise ValueError(uid)
            picks.append((uid, index, image))
        finally:
            video.release()
    manifest = [dict(uid=uid, frame=f, sha256=hashlib.sha256(img.tobytes()).hexdigest())
                for uid, f, img in picks]
    batch = hashlib.sha256(json.dumps(manifest).encode()).hexdigest()[:16]
    folder = OUT / batch
    folder.mkdir(parents=True, exist_ok=True)
    tiles = []
    for i, (_, _, img) in enumerate(picks):
        if not cv2.imwrite(str(folder / f"{i}.png"), img):
            raise OSError(folder)
        tile = np.zeros((206, 256, 3), np.uint8)
        h, w = img.shape[:2]
        scale = min(256 / w, 182 / h)
        small = cv2.resize(img, (round(w * scale), round(h * scale)))
        x = (256 - small.shape[1]) // 2
        tile[:small.shape[0], x:x+small.shape[1]] = small
        cv2.putText(tile, str(i+1), (5, 201), 0, .55, (255, 255, 255), 1)
        tiles.append(tile)
    for start in range(0, count, 16):
        page = tiles[start:start+16]
        page += [np.zeros_like(page[0])] * (16 - len(page))
        cv2.imwrite(str(folder / f"sheet{start//16}.jpg"),
                    np.vstack([np.hstack(page[j:j+4]) for j in range(0, 16, 4)]))
    (folder / "manifest.json").write_text(json.dumps(manifest))
    html = Path(__file__).with_name("review.html").read_text(encoding="utf8")
    (folder / "review.html").write_text(html.replace("__BATCH__", batch).replace("__COUNT__", str(count)),
                                        encoding="utf8")
    print(folder / "review.html")


def consensus(reviews, size):
    if not reviews or any(len(r) != size or set(r) - VALID for r in reviews):
        raise ValueError("Each review must contain one A-Z, ? or - per frame")
    return "".join(v[0] if len(set(v)) == 1 else "?" for v in zip(*reviews))


def score(paths):
    import torch
    from src.pipeline.hands import HandTracker, retry_digit
    from src.pipeline.classifier import StaticClassifier, HeldClassifier

    records = [json.loads(path.read_text(encoding="utf8")) for path in paths]
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Supply distinct review files")
    batch = records[0]["batch"]
    if any(r["batch"] != batch for r in records) or len(batch) != 16 or set(batch) - set(string.hexdigits):
        raise ValueError("Reviews must refer to the same batch")
    folder = OUT / batch
    manifest = json.loads((folder / "manifest.json").read_text())
    if hashlib.sha256(json.dumps(manifest).encode()).hexdigest()[:16] != batch:
        raise ValueError("Manifest mismatch")
    reviews = [r["labels"] for r in records]
    labels = consensus(reviews, len(manifest))
    torch.set_num_threads(1)
    base = StaticClassifier()
    models = {"static": base, "enhanced": HeldClassifier("enhanced", base), "auto": HeldClassifier("auto", base)}
    tracker = HandTracker(recover=True)
    plain = HandTracker()
    rows = []
    try:
        for i, (entry, truth) in enumerate(zip(manifest, labels)):
            img = cv2.imread(str(folder / f"{i}.png"))
            if img is None or hashlib.sha256(img.tobytes()).hexdigest() != entry["sha256"]:
                raise ValueError(f"Changed frame {i+1}")
            rec = tracker(img)
            auto_rec = retry_digit(img, plain, plain(img))
            row = dict(number=i+1, label=truth, hands=int(rec["present"].sum()),
                       auto_hands=int(auto_rec["present"].sum()))
            for mode, model in models.items():
                probs = model.predict(auto_rec if mode == "auto" else rec)
                row[mode] = model.symbols[int(probs.argmax())] if probs is not None else "-"
            rows.append(row)
    finally:
        tracker.close()
        plain.close()
    known = [r for r in rows if r["label"] in string.ascii_uppercase]
    summary = dict(batch=batch, total=len(rows), reviews=len(paths), uncertain=labels.count("?"),
                   no_sign=labels.count("-"), labelled=len(known), missed=sum(not r["hands"] for r in known),
                   auto_missed=sum(not r["auto_hands"] for r in known),
                   correct={m: sum(r[m] == r["label"] for r in known) for m in models})
    if len(paths) > 1:
        summary["unanimous_including_uncertain"] = sum(len(set(v)) == 1 for v in zip(*reviews))
    report = folder / ("score-" + hashlib.sha256(json.dumps(reviews).encode()).hexdigest()[:10] + ".json")
    report.write_text(json.dumps(dict(summary=summary, rows=rows), indent=2))
    print(summary, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--score", nargs="+", type=Path)
    args = parser.parse_args()
    score(args.score) if args.score else prepare(args.seed, args.count)

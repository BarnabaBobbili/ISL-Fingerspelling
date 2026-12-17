"""Read-only alignment audit. Generate a blind local review sheet and score reviewed frames."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch

from src.extraction import align_real_frames as align
from src.pipeline.classifier import StaticClassifier, LETTERS
from src.pipeline.hands import HandTracker

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "cache/frame_audit"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def prepare(all_frames=False):
    OUT.mkdir(exist_ok=True)
    ann = {r["uid"]: r["text"] for r in read(align.ANN_CSV)}
    model = align.load_bilstm()
    groups = {k: [] for k in ("accepted", "low_posterior", "rejected")}
    missing = []
    for row in read(ROOT / "cache/final_split.csv"):
        if row["split"] != "test":
            continue
        uid = row["uid"]
        if uid not in ann:
            missing.append(uid)
            continue
        text = "".join(c for c in ann[uid].lower() if c in align.CHAR_TO_IDX)
        lp = align.posteriors(model, uid)
        err = align.edit_distance(align.greedy_decode(lp), text) / len(text)
        target = [align.CHAR_TO_IDX[c] for c in text]
        spans = align.ctc_forced_align(lp, target)
        if spans is None:
            raise ValueError(uid)
        for k, (a, b) in enumerate(spans):
            scores = lp[a:b+1, target[k]]
            group = "rejected" if err > .15 else "low_posterior" if np.exp(scores.max()) < .6 else "accepted"
            groups[group].append((uid, a + int(scores.argmax()), group, text[k].upper()))
    print("Missing annotations excluded", missing)
    print("Candidate counts", {k: len(v) for k, v in groups.items()})
    if all_frames:
        # Compare both models using the same cached, plain (no recovery) tracker.
        from src.pipeline.classifier import HeldClassifier
        from src.pipeline.features import to_px
        base = StaticClassifier(ROOT / "checkpoints/dh_gat_v2_main.pt")
        net = HeldClassifier("enhanced", base).model
        for group, rows in groups.items():
            coords, flags, targets = [], [], []
            cache = {}
            for uid, f, _, ch in rows:
                if uid not in cache:
                    cache[uid] = dict(np.load(ROOT / f"cache/cont_v2/{uid}.npz"))
                d = cache[uid]
                coords.append(to_px(d["lm"][f], d["wh"]))
                flags.append(d["present"][f])
                targets.append(LETTERS.index(ch))
            x, p = np.stack(coords), np.stack(flags)
            probs = base.predict_batch(x, p, bs=96)
            with torch.inference_mode():
                extra = net(torch.from_numpy(x), torch.from_numpy(p))[:, :26].softmax(1).numpy()
            print(group, "total / detected / original / blend", len(p), p.any(1).sum(),
                  *[int(((q.argmax(1) == targets) & p.any(1)).sum()) for q in (probs, probs + extra)])
        return
    rng = np.random.default_rng(42)
    picks = []
    for rows in groups.values():
        rng.shuffle(rows)
        picks.extend(rows[:16])
    rng.shuffle(picks)
    tiles = []
    for i, (uid, f, _, _) in enumerate(picks):
        cap = cv2.VideoCapture(str(align.VIDEO_DIR / f"{uid}.mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, image = cap.read()
        cap.release()
        if not ok:
            raise ValueError((uid, f))
        cv2.imwrite(str(OUT / f"{i}.png"), image)
        tile = cv2.resize(image, (240, 180))
        cv2.putText(tile, str(i), (4, 22), 0, .7, (0, 255, 255), 2)
        tiles.append(tile)
    with (OUT / "key.csv").open("w", newline="") as f:
        csv.writer(f).writerows(picks)
    for i in range(0, len(tiles), 16):
        group = tiles[i:i+16]
        group += [np.zeros_like(tiles[0])] * (16 - len(group))
        cv2.imwrite(str(OUT / f"sheet{i}.jpg"), np.vstack([np.hstack(group[j:j+4]) for j in range(0, 16, 4)]))


def score(labels):
    with (OUT / "key.csv").open(newline="") as f:
        rows = list(csv.reader(f))
    if len(labels) != len(rows) or set(labels) - set(LETTERS + ["?"]):
        raise ValueError("One A-Z or ? per tile, in numeric order")
    tracker, clf = HandTracker(recover=True), StaticClassifier()
    stats = {}
    for i, ((uid, frame, group, transcript), label) in enumerate(zip(rows, labels)):
        pred = clf.predict(tracker(cv2.imread(str(OUT / f"{i}.png"))))
        result = LETTERS[pred.argmax()] if pred is not None else "-"
        counts = stats.setdefault(group, np.zeros(5, dtype=int))
        counts += [1, result == transcript, label != "?", label == transcript, label == result]
        print(i, uid, frame, group, transcript, label, result)
    tracker.close()
    print("total, matches transcript, reviewed, review agrees transcript, matches review", stats)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", help="blind labels in tile order, ? for ambiguous frames")
    parser.add_argument('--all-frames', action='store_true')
    args = parser.parse_args()
    score(args.labels) if args.labels else prepare(args.all_frames)

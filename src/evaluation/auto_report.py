"""Score Auto with no preceding text. Use the server tracking path on held-out digits."""
import argparse
from collections import Counter

import cv2
import numpy as np
import torch

from src.models.gesture import SYMBOLS
from src.pipeline.classifier import HeldClassifier, StaticClassifier
from src.pipeline.hands import HandTracker, retry_digit
from src.static.train_gesture import ROOT, dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recover", action="store_true", help="compare with second-hand recovery")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data, _, _, _, _, _ = dataset()
    clf = HeldClassifier("auto", StaticClassifier())
    tracker = HandTracker(recover=args.recover)
    real = dict(np.load(ROOT / ("cache/static_v2r" if args.recover else "cache/static_v2") / "real.npz"))
    idx = {name: i for i, name in enumerate(real["name"])}
    try:
        for source in ("real", "isl_data", "static_isl"):
            pairs = Counter()
            mask = (data["group"] == "test") & (data["source"] == source)
            for i in np.flatnonzero(mask):
                if source == "real":
                    rec = {k: real[k][idx[data["name"][i]]] for k in ("lm", "wh", "present")}
                else:
                    path = ROOT / "data" / data["name"][i]
                    image = cv2.imread(str(path))
                    if image is None:
                        raise FileNotFoundError(path)
                    rec = retry_digit(image, tracker, tracker(image))
                scores = clf.predict(rec)
                pred = "-" if scores is None else SYMBOLS[scores.argmax()]
                pairs[SYMBOLS[data["label"][i]], pred] += 1
            correct = sum(n for (a, b), n in pairs.items() if a == b)
            missed = sum(n for (_, b), n in pairs.items() if b == "-")
            wrong_type = sum(n for (a, b), n in pairs.items() if b != "-" and a.isdigit() != b.isdigit())
            print(source, "correct / total / undetected / wrong type", correct, sum(pairs.values()),
                  missed, wrong_type, flush=True)
            print([(a, b, n) for (a, b), n in pairs.most_common() if a != b][:8], flush=True)
    finally:
        tracker.close()


if __name__ == "__main__":
    main()

"""Compare held-out ISL_DATA and real frames. Also measure digit-to-letter confusions."""
import cv2
import numpy as np
import torch

from src.models.gesture import GestureNet, SYMBOLS
from src.pipeline.classifier import StaticClassifier, HeldClassifier
from src.pipeline.hands import HandTracker, retry_digit
from src.static.train_gesture import dataset
from src.static.train_v2 import ROOT, to_px


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    for external in (True, False):
        name = "xsrc_r" if external else "main_r"
        clf = StaticClassifier(ROOT / f"checkpoints/dh_gat_v2_{name}.pt")
        path = ROOT / ("cache/gesture_holdout.pt" if external else "checkpoints/gesture.pt")
        net = GestureNet().eval()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
        source = "isl_data" if external else "real"
        data = dict(np.load(ROOT / f"cache/static_v2r/{source}.npz"))
        if not external:
            data = {k: v[data["split"] == "test"] for k, v in data.items()}
        x, p, y = to_px(data)
        base = torch.from_numpy(clf.predict_batch(x.numpy(), p.numpy(), bs=96))
        extra = torch.cat([net(x[i], p[i])[:, :26].softmax(1)
                           for i in torch.arange(len(y)).split(256)])
        for title, probs in (("original", base), ("geometry", extra), ("blend", base + extra)):
            ok = (probs.argmax(1) == y) & p.any(1)
            print(source, title, int(ok.sum()), len(y), round(ok.float().mean().item(), 4),
                  {SYMBOLS[k]: round(ok[y == k].float().mean().item(), 3)
                   for k in range(26) if (y == k).any()}, flush=True)
    data, _, _, _, _, _ = dataset()
    digits, tracker = HeldClassifier("digits"), HandTracker()
    missed = ((data["group"] == "test") & (data["label"] >= 26) & ~data["present"].any(1))
    recovered = correct = 0
    for i in np.flatnonzero(missed):
        frame = cv2.imread(str(ROOT / "data" / data["name"][i]))
        rec = retry_digit(frame, tracker, {k: data[k][i] for k in ("wh", "present", "lm")})
        if rec["present"].any():
            recovered += 1
            correct += int(digits.predict(rec, frame).argmax() == data["label"][i] - 26)
    tracker.close()
    print("digit misses / recovered / correct", int(missed.sum()), recovered, correct)
    for source in ("static_isl", "isl_data"):
        x, p, y = to_px(dict(np.load(ROOT / f"cache/digits_{source}.npz")))
        # Force a letter prediction to reveal collisions, not digit performance.
        pred = clf.predict_batch(x.numpy(), p.numpy(), bs=96).argmax(1)
        for k in y.unique():
            mask = (y == k) & p.any(1)
            freq = np.bincount(pred[mask.numpy()], minlength=26)
            print(source, SYMBOLS[k], int(mask.sum()),
                  [(SYMBOLS[j], int(freq[j])) for j in freq.argsort()[-3:][::-1]])


if __name__ == "__main__":
    main()

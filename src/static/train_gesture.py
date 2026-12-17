"""Train the optional held-gesture model. Run extract_digits first."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from src.models.gesture import GestureNet, SYMBOLS, crop, fuse
from src.static import benchmark as bm
from src.static.train_v2 import augment, to_px, ROOT


def dataset(holdout=False):
    rng = np.random.default_rng(42)
    parts = []
    for source in ("static_isl", "isl_data", "real"):
        data = dict(np.load(ROOT / "cache/static_v2r" / (source + ".npz")))
        groups = [data]
        if source != "real":
            groups.append(dict(np.load(ROOT / f"cache/digits_{source}.npz")))
        for d in groups:
            if source == "real":
                split = d["split"]
            elif holdout and source == "isl_data":
                split = np.full(len(d["label"]), "external")
            elif d is data:
                split = np.where(bm.legacy_split_mask(d, source, "train"), "train", "skip")
            else:
                # Hold out the last fifth by file number within each digit and source.
                split = np.full(len(d["label"]), "train")
                for label in np.unique(d["label"]):
                    ids = np.flatnonzero(d["label"] == label)
                    ids = sorted(ids, key=lambda i: int(Path(d["name"][i]).stem.split()[0]))
                    split[ids[int(.8 * len(ids)):]] = "test"
            d["group"] = split
            d["source"] = np.full(len(split), source)
            parts.append(bm.subset(d, split != "skip"))
    data = bm.concat(parts)
    x, p, y = to_px(data)
    train = np.flatnonzero((data["group"] == "train") & p.any(1).numpy())
    # Balanced RGB subset to keep CPU decoding inexpensive.
    rgb_ids = []
    for source in np.unique(data["source"]):
        for k in range(36):
            ids = train[(data["source"][train] == source) & (data["label"][train] == k)]
            rgb_ids.extend(rng.permutation(ids)[:100])
    return data, x, p, y, torch.tensor(train), torch.tensor(rgb_ids)


def patches(data, x, p, ids):
    def load(i):
        path = ROOT / "data" / data["name"][i].replace("\\", "/")
        frame = cv2.imread(str(path))
        if frame is None:
            raise FileNotFoundError(path)
        return crop(frame, x[i].numpy(), p[i].numpy())
    with ThreadPoolExecutor(4) as pool:
        return torch.from_numpy(np.stack(list(pool.map(load, ids.tolist())))).permute(0, 3, 1, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", action="store_true", help="exclude ISL_DATA entirely")
    parser.add_argument("--epochs", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    data, x, p, y, train, ids = dataset(args.holdout)
    print("training", len(train), "RGB", len(ids), flush=True)
    model = GestureNet()
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.0002)
    weights = y[train].bincount(minlength=36).float().clamp_min(1).reciprocal()[y[train]]
    with ThreadPoolExecutor(1) as loader:
        future = loader.submit(patches, data, x, p, ids)
        for epoch in range(args.epochs):
            sample = train[torch.multinomial(weights, 16384, replacement=True)]
            for i in sample.split(512):
                lm, pr = augment(x[i], p[i], p_drop=.05, strong=epoch % 3 == 0)
                loss = F.cross_entropy(model(lm, pr), y[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
            if epoch == 4:
                rgb = future.result()
            if epoch >= 4:
                for i in torch.randperm(len(ids)).split(256):
                    patch = rgb[i].float()
                    flip = torch.rand(len(i)) < .5
                    patch[flip] = patch[flip].flip(-1)
                    patch += torch.randn_like(patch) * 4
                    rgb_loss = F.cross_entropy(model.appearance(patch), y[ids[i]])
                    opt.zero_grad()
                    rgb_loss.backward()
                    opt.step()
            scheduler.step()
            print(epoch + 1, round(loss.item(), 3), flush=True)
    path = ROOT / ("cache/gesture_holdout.pt" if args.holdout else "checkpoints/gesture.pt")
    path.parent.mkdir(exist_ok=True)
    torch.save(dict(state=model.state_dict(), symbols=SYMBOLS, epochs=args.epochs,
                    holdout=args.holdout, seed=42), path)
    model.eval()
    with torch.inference_mode():
        for source in np.unique(data["source"]):
            test = (data["group"] == ("external" if source == "isl_data" and args.holdout else "test"))
            for digits in [False, True]:
                mask = torch.tensor(test & (data["source"] == source)) & ((y >= 26) == digits)
                if not mask.any():
                    continue
                valid = torch.where(mask & p.any(1))[0]
                section = slice(26, 36) if digits else slice(26)
                target = y[valid] - (26 if digits else 0)
                shape = torch.cat([model(x[i], p[i]) for i in valid.split(512)])[:, section]
                pixels = patches(data, x, p, valid)
                rgb = torch.cat([model.appearance(batch) for batch in pixels.split(256)])[:, section]
                print(source, "digits" if digits else "letters", "total", int(mask.sum()),
                      "detected", len(valid), "correct shape / hybrid",
                      int((shape.argmax(1) == target).sum()),
                      int((fuse(shape, rgb).argmax(1) == target).sum()), flush=True)


if __name__ == "__main__":
    main()

"""Export one representative, confident single-hand pose per digit without editing poses.json."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def build():
    result = {}
    for source in ("static_isl", "isl_data"):
        data = dict(np.load(ROOT / f"cache/digits_{source}.npz"))
        for label in np.unique(data["label"]):
            mask = (data["label"] == label) & (data["present"].sum(1) == 1)
            idx = np.flatnonzero(mask)
            side = np.bincount(data["hand"][idx, 0]).argmax()
            idx = idx[data["hand"][idx, 0] == side]
            idx = idx[np.argsort(-data["score"][idx, 0])[:100]]
            wh = data["wh"][idx]
            coords = data["lm"][idx, 0] * wh[:, None, [0, 1, 0]] * [1, -1, -1]
            coords -= coords[:, :1].copy()
            coords /= np.linalg.norm(coords[:, 9], axis=-1)[:, None, None].clip(1e-6)
            dist = np.linalg.norm(coords - np.median(coords, axis=0), axis=-1).mean(1)
            pose = coords[dist.argmin()].round(5).tolist()
            result[str(int(label) - 26)] = dict(hands=1, raw=[pose], touched=[pose],
                                               contacts=[], chir=[1 if side == 0 else -1], source=source)
    assert len(result) == 10
    (ROOT / "app/static/data/digits.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    build()

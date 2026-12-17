"""python -m src.static.extract_digits. Raw digit landmarks, independent of letter caches."""
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from src.static import extract_v2 as ex

SOURCES = {"static_isl": "static-isl-dataset/Static_ISL", "isl_data": "ISL_DATA"}


def extract(name):
    image = cv2.imread(str(ex.ROOT / "data" / name))
    if image is None:
        raise ValueError(name)
    rec = ex.detect_hands(image, ex._DET, recover=False)
    return dict(rec, label=26 + int(Path(name).parent.name), name=name)


if __name__ == "__main__":
    (ex.ROOT / "cache").mkdir(exist_ok=True)
    with Pool(4, initializer=ex._init_worker) as pool:
        for source, folder in SOURCES.items():
            paths = sorted(p.relative_to(ex.ROOT / "data").as_posix()
                           for p in (ex.ROOT / "data" / folder).glob("[0-9]/*")
                           if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
            print(source, len(paths), flush=True)
            rows = pool.map(extract, paths, chunksize=16)
            np.savez_compressed(ex.ROOT / "cache" / f"digits_{source}.npz",
                                **{k: np.stack([r[k] for r in rows]) for k in rows[0]})

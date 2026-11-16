"""Compose the sign for P from real hand landmarks and write it into app/static/data/poses.json.

The detected P pose is unusable (both hands detected as right hands, the index of the stem hand lies sideways, the
ring hand is upside down).  P is composed instead from two detected hands that are already reliable:

  stem hand  - the left-hand stem of D (fist, index up), turned so the index is exactly vertical
  ring hand  - the left-hand 'O' ring of B (thumb tip and index tip joined), turned upright with the palm facing the
               stem and moved so the ring touches the tip of the stem

    python -m src.avatar.fix_p            # edits app/static/data/poses.json in place
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
POSES = ROOT / "app" / "static" / "data" / "poses.json"


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def hand_frame(P):
    """right-handed frame (columns x, y, p): y = wrist -> middle MCP, p = palm side (where the curled fingers go)."""
    y = _unit(P[9] - P[0])
    p = P[12] - P[9]
    p = _unit(p - (p @ y) * y)
    x = np.cross(y, p)
    return np.stack([x, y, p], 1)


def rotate_about(P, R, origin):
    return (P - origin) @ R.T + origin


def turn(P, y_to, p_to=None, about=None):
    """rotate hand P so its y axis points along y_to (and its palm side along p_to if given)."""
    F = hand_frame(P)
    y_to = _unit(np.asarray(y_to, float))
    if p_to is None:
        p_to = F[:, 2]
    p_to = np.asarray(p_to, float)
    p_to = _unit(p_to - (p_to @ y_to) * y_to)
    T = np.stack([np.cross(y_to, p_to), y_to, p_to], 1)
    R = T @ F.T
    return rotate_about(P, R, P[0] if about is None else about)


def gap(a, b, ra, rb):
    from src.avatar import touch
    return float(np.linalg.norm(a - b) - (touch.RADIUS[ra] + touch.RADIUS[rb]))


def compose(D, B, ring_dx=0.0, ring_dy=0.0, ring_dz=0.0, palm=(-1.0, 0.0, 0.25), lean=0.0):
    stem = np.array(D["touched"][0], float)                  # hand slot 0 of D (chirality +1), index up
    ring = np.array(B["touched"][1], float)                  # hand slot 1 of B (chirality -1), thumb + index ring

    # 1. stem hand: turn about its wrist so the index finger (MCP 5 -> tip 8) is exactly vertical
    idx_dir = stem[8] - stem[5]
    up = np.array([0.0, 1.0, 0.0])
    ax = np.cross(idx_dir, up)
    s, c = np.linalg.norm(ax), float(_unit(idx_dir) @ up)
    if s > 1e-6:
        ax = ax / s
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        R = np.eye(3) + s * K + (1 - c) * (K @ K)
        stem = rotate_about(stem, R, stem[0])
    stem[:, 0] -= stem[0, 0]                                 # wrist at x = 0 (keeps the pair centred)
    stem[:, 1] -= stem[0, 1] + 0.15

    # 2. ring hand: upright (fingers up, leaning a little toward the stem), palm facing the stem
    ring = turn(ring, (-lean, 1.0, 0.0), palm)
    centre = (ring[4] + ring[8]) / 2                         # middle of the ring (thumb tip / index tip)
    tip = stem[8]
    r = np.linalg.norm(ring[4] - ring[8]) / 2 + 0.17         # the ring wall touches the stem tip
    want = tip + np.array([r + ring_dx, ring_dy, ring_dz])
    ring = ring + (want - centre)
    return stem, ring


def main():
    d = json.loads(POSES.read_text())
    L = d["letters"]
    stem, ring = compose(L["D"], L["B"])
    j = min((8, 4), key=lambda k: abs(gap(stem[8], ring[k], 8, k)))     # ring landmark nearest the stem tip
    v = stem[8] - ring[j]
    ring = ring + _unit(v) * gap(stem[8], ring[j], 8, j)                # close the remaining gap so the tip touches the ring
    gaps = [gap(stem[8], ring[8], 8, 8), gap(stem[8], ring[4], 8, 4)]
    g = min(gaps, key=abs)
    pair = [stem.round(4).tolist(), ring.round(4).tolist()]
    L["P"] = {"hands": 2, "raw": pair, "touched": pair,
              "contacts": [{"a": 8, "b": 4 if abs(gaps[1]) < abs(gaps[0]) else 8, "target": 0.165,
                            "gap_raw": round(g, 4), "gap_touched": round(g, 4)}],
              "n_candidates": 0, "chir": [1, -1], "source": "composed"}
    POSES.write_text(json.dumps(d, separators=(",", ":")))
    print("P written, contact gap", round(g, 3))


if __name__ == "__main__":
    main()

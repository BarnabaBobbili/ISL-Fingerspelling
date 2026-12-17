"""
src/pipeline/classifier.py
==========================
Calibrated static-letter classifier (DH-GAT v2) for live frames.
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.models.dh_gat_v2 import DHGATv2  # noqa: E402
from src.models.gesture import GestureNet, SYMBOLS, crop, fuse
from src.pipeline.hands import to_px  # noqa: E402

LETTERS = [chr(65 + i) for i in range(26)]

# Checkpoint used by the app. Models whose file name ends in "_r" were trained on landmarks
# extracted WITH second-hand recovery and must be fed by HandTracker(recover=True).
DEFAULT_CKPT = ROOT / "checkpoints" / "dh_gat_v2_main_r.pt"


class StaticClassifier:
    mode = 'static'
    symbols = SYMBOLS[:26]

    def __init__(self, ckpt: Path = None, device: str = "cpu"):
        ckpt = Path(ckpt or DEFAULT_CKPT)
        self.recover = ckpt.stem.endswith("_r")          # which tracker mode this model expects
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        self.model = DHGATv2(**ck["cfg"])
        self.model.load_state_dict(ck["model_state"])
        self.model.eval().to(device)
        self.temperature = float(ck.get("temperature", 1.0))
        self.device = device

    @torch.no_grad()
    def predict(self, rec: dict):
        """rec from HandTracker -> probs (26,) float32 or None when no hand is visible."""
        if not rec["present"].any():
            return None
        lm = torch.from_numpy(to_px(rec)).float()[None]
        pr = torch.from_numpy(rec["present"])[None]
        logits = self.model.forward_raw(lm.to(self.device), pr.to(self.device))
        return torch.softmax(logits / self.temperature, -1)[0].cpu().numpy()

    @torch.no_grad()
    def predict_batch(self, lm_px: np.ndarray, present: np.ndarray, bs: int = 512) -> np.ndarray:
        """lm_px (N,2,21,3) aspect-corrected, present (N,2) -> probs (N,26)."""
        out = []
        for i in range(0, len(lm_px), bs):
            lg = self.model.forward_raw(torch.from_numpy(lm_px[i:i + bs]).float(),
                                        torch.from_numpy(present[i:i + bs]))
            out.append(torch.softmax(lg / self.temperature, -1).numpy())
        return np.concatenate(out) if out else np.zeros((0, 26), np.float32)


class HeldClassifier:
    """Recognise held signs within a selected vocabulary or across all 36 classes."""
    def __init__(self, mode, letters=None):
        if mode not in ("digits", "enhanced", "auto") or (mode != "digits" and letters is None):
            raise ValueError(mode)
        self.mode, self.letters = mode, letters
        self.symbols = SYMBOLS if mode == "auto" else (SYMBOLS[26:] if mode == "digits" else SYMBOLS[:26])
        ck = torch.load(ROOT / "checkpoints/gesture.pt", map_location="cpu", weights_only=True)
        if ck["symbols"] != SYMBOLS or ck["holdout"]:
            raise ValueError("Unexpected gesture checkpoint")
        self.model = GestureNet().eval()
        self.model.load_state_dict(ck["state"])

    @torch.inference_mode()
    def predict(self, rec, frame=None):
        if not rec["present"].any():
            return None
        px = to_px(rec)
        logits = self.model(torch.from_numpy(px[None]), torch.from_numpy(rec["present"][None]))
        if self.mode != "digits":
            letters = (self.letters.predict(rec) + logits[:, :26].softmax(-1)[0].numpy()) / 2
            if self.mode == "enhanced":
                return letters
            # Keep the learned letter/digit mass. A letter-only softmax would
            # otherwise give high confidence even on a clear digit.
            joint = logits.softmax(-1)[0].numpy()
            joint[:26] = letters * joint[:26].sum()
            return joint
        shape = logits[:, 26:]
        if frame is None:
            return shape.softmax(-1)[0].numpy()
        patch = torch.from_numpy(crop(frame, px, rec["present"])).permute(2, 0, 1)[None]
        return fuse(shape, self.model.appearance(patch)[:, 26:])[0].numpy()

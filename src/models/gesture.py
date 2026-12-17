"""Compact geometric attention and optional hand appearance for held gestures."""
import cv2
import numpy as np
import torch
from torch import nn


from src.models.dh_gat_v2 import PARENT, featurize

SYMBOLS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def crop(frame, lm, present):
    """32px RGB crop, square with replicated borders. lm is in pixel units."""
    pts = lm[present, :, :2].reshape(-1, 2)
    center = (pts.max(0) + pts.min(0)) / 2
    scale = max(float(np.ptp(pts, axis=0).max()) * 1.35, 2) / 32
    matrix = np.column_stack([np.eye(2) * scale, center - 15.5 * scale])
    patch = cv2.warpAffine(frame, matrix, (32, 32), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE)
    return cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)


class GestureNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(12, 16)
        self.key = nn.Linear(12, 16)
        self.shape = nn.Sequential(nn.Linear(42 * 12 + 10 * 4 + 4, 192),
                                   nn.LayerNorm(192), nn.GELU(), nn.Dropout(.2),
                                   nn.Linear(192, 128), nn.GELU(), nn.Linear(128, 36))
        self.rgb = nn.Sequential(
            nn.Conv2d(3, 16, 5, 2, 2), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 48, 3, 2, 1), nn.BatchNorm2d(48), nn.ReLU(),
            nn.Flatten(), nn.Dropout(.25), nn.Linear(48 * 4 * 4, 36))

    def forward(self, lm, present):
        node, glob = featurize(lm, present)
        unit = node[..., 6:9]
        angles = (unit * unit[:, :, PARENT]).sum(-1, keepdim=True)
        node = torch.cat([node, angles], -1).clamp(-5, 5)
        tips = node[:, :, 4::4]
        # Each fingertip attends to the opposite hand, biased towards nearby joints.
        other = node.flip(1)
        delta = other[:, :, None, :, :3] - tips[:, :, :, None, :3]
        dist = delta[..., :2].norm(dim=-1)
        score = self.query(tips) @ self.key(other).transpose(-1, -2) / 4 - 4 * dist
        messages = torch.cat([delta, dist.unsqueeze(-1)], -1)
        contact = (score.softmax(-1).unsqueeze(-1) * messages).sum(-2)
        contact = contact * present.all(1)[:, None, None, None]
        return self.shape(torch.cat([node.flatten(1), contact.flatten(1), glob], 1))

    def appearance(self, rgb):
        x = rgb.float()
        return self.rgb((x - x.mean((2, 3), keepdim=True)) / x.std((2, 3), keepdim=True).clamp_min(12))


def fuse(geometry, appearance):
    """Limit appearance influence on confident poses."""
    p, q = geometry.softmax(-1), appearance.softmax(-1)
    w = (1 - p.amax(-1, keepdim=True)) * q.amax(-1, keepdim=True)
    return p.lerp(q, w)

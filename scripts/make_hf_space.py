"""Stage everything the web app needs into hf_space/, ready to push to a Hugging Face Space.

    python scripts/make_hf_space.py

hf_space/ is a self-contained folder (app, src, the deployed checkpoints, hand model, Dockerfile and the
Space README with its YAML header). It is git-ignored in this repository; push it to the Space repository
(see docs/deploy-huggingface.md)."""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "hf_space"
CHECKPOINTS = ["dh_gat_v2_main.pt", "dh_gat_v2_main_r.pt", "cont_best.pt"]
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "node_modules")

README = """---
title: ISL Fingerspelling
emoji: 🤟
colorFrom: blue
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

Indian Sign Language fingerspelling recognition and 3D avatar demo: live webcam recognition, video upload,
text-to-sign avatar, alphabet reference and documentation. Source: https://github.com/BarnabaBobbili/ISL-Fingerspelling
"""

GITATTRIBUTES = """*.pt filter=lfs diff=lfs merge=lfs -text
*.task filter=lfs diff=lfs merge=lfs -text
*.glb filter=lfs diff=lfs merge=lfs -text
*.wasm filter=lfs diff=lfs merge=lfs -text
"""

if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir()
shutil.copytree(ROOT / "app", OUT / "app", ignore=SKIP)
shutil.copytree(ROOT / "src", OUT / "src", ignore=SKIP)
(OUT / "checkpoints").mkdir()
for c in CHECKPOINTS:
    shutil.copy2(ROOT / "checkpoints" / c, OUT / "checkpoints" / c)
for f in ("hand_landmarker.task", "Dockerfile", "requirements-server.txt"):
    shutil.copy2(ROOT / f, OUT / f)
(OUT / "README.md").write_text(README, encoding="utf8")
(OUT / ".gitattributes").write_text(GITATTRIBUTES, encoding="utf8")
size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6
print(f"hf_space/ ready ({size:.0f} MB)")

"""Run with python -m unittest discover -s tests -p test_gesture.py."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.pipeline import ctc
from src.pipeline.classifier import HeldClassifier, StaticClassifier
from src.pipeline.hold import Recognizer
from src.pipeline.streaming import StreamingSession

ROOT = Path(__file__).resolve().parents[1]


class GestureTests(unittest.TestCase):
    def test_digits(self):
        clf = HeldClassifier("digits")
        poses = json.loads((ROOT / "app/static/data/digits.json").read_text())
        self.assertEqual(set(poses), set(clf.symbols))
        for digit, pose in poses.items():
            lm = np.zeros((2, 21, 3), np.float32)
            lm[0] = np.array(pose["raw"][0]) * [.16, -.16, -.16] + [.5, .7, 0]
            rec = dict(lm=lm, present=np.array([True, False]), wh=np.array([320, 320]))
            probs = clf.predict(rec)
            self.assertEqual(str(probs.argmax()), digit)
            rgb = clf.predict(rec, np.zeros((320, 320, 3), np.uint8))
            self.assertAlmostEqual(float(rgb.sum()), 1., places=5)
            hold = Recognizer(symbols=clf.symbols)
            for i in range(12):
                out = hold.step(rec, probs, i/30, i)
            self.assertEqual(out["text"], digit)
        self.assertEqual(len(HeldClassifier("enhanced", StaticClassifier()).predict(rec)), 26)
        rec["present"][:] = False
        self.assertIsNone(clf.predict(rec))

    def test_beam(self):
        lp = np.full((3, 27), -100.)
        lp[0, 0] = lp[2, 0] = lp[1, 26] = 0
        self.assertEqual([x[:2] for x in ctc.prefix_beam_with_pos(lp)], [("a", 0), ("a", 2)])
        lp = np.full((2, 27), -100.)
        lp[:, 0], lp[:, 26] = np.log(.4), np.log(.6)
        self.assertEqual(ctc.greedy_decode(lp), "")
        self.assertEqual(ctc.prefix_beam_with_pos(lp)[0][0], "a")

    def test_pending_flush(self):
        class Fake:
            trunk = temp = None

            def log_probs(self, features):
                self.seen = len(features)
                return np.zeros((self.seen, 27))

        model = Fake()
        session = StreamingSession(model)
        rec = dict(lm=np.zeros((2, 21, 3)), present=np.array([True, False]), wh=[1, 1])
        with patch("src.pipeline.streaming.F.static_part", return_value=np.zeros((4, 344))) as trunk:
            session.step(rec, 0)
            session.step(rec, .1)
            trunk.assert_not_called()
            self.assertEqual(session.flush(), "A ")
            self.assertEqual(model.seen, 4)
            trunk.assert_called_once()


if __name__ == "__main__":
    unittest.main()

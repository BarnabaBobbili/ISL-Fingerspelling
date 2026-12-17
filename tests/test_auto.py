"""Regression tests for mixed held signs and the blind-review protocol."""
import unittest

import numpy as np

from src.evaluation.blind_frames import consensus
from src.models.gesture import SYMBOLS
from src.pipeline.hold import Recognizer, contextual_scores
from src.pipeline.classifier import HeldClassifier, StaticClassifier


class AutoTests(unittest.TestCase):
    def test_prior(self):
        scores = np.zeros(36)
        i, one = SYMBOLS.index("I"), SYMBOLS.index("1")
        scores[i], scores[one] = .51, .49
        self.assertEqual(contextual_scores(scores, "A").argmax(), i)
        self.assertEqual(contextual_scores(scores, "7").argmax(), one)
        self.assertEqual(contextual_scores(scores, "7 ").argmax(), i)
        scores[i], scores[one] = .8, .2
        np.testing.assert_equal(contextual_scores(scores, "7"), scores)

    def test_hold_and_correction(self):
        rec = dict(lm=np.zeros((2, 21, 3)), present=np.array([True, False]), wh=[1, 1])
        reader = Recognizer(symbols=SYMBOLS)
        def hold(symbol, start):
            probs = np.eye(36)[SYMBOLS.index(symbol)]
            for i in range(10):
                reader.step(rec, probs, (start + i) / 30, start + i)
        hold("V", 0)
        self.assertEqual(reader.choices(), "28")
        reader.correct("X")
        self.assertEqual(reader.text, "V")
        reader.correct("2")
        hold("V", 10)
        self.assertEqual(reader.text, "2")
        self.assertEqual(reader.letters[-1][0], "2")
        reader.step(rec, None, 1)
        hold("A", 32)
        self.assertEqual(reader.text, "2A")
        reader.reset()
        self.assertFalse(reader.choices())

    def test_joint_output(self):
        clf = HeldClassifier("auto", StaticClassifier())
        rec = dict(lm=np.zeros((2, 21, 3), np.float32), present=np.array([True, False]), wh=[1, 1])
        probs = clf.predict(rec)
        self.assertEqual(len(probs), 36)
        self.assertAlmostEqual(float(probs.sum()), 1., places=5)
        rec["present"][:] = False
        self.assertIsNone(clf.predict(rec))

    def test_blind_review(self):
        self.assertEqual(consensus(["AB?-C", "AA?-C"], 5), "A??-C")
        for invalid in [["A"], ["A1"], ["AB", "ABZ"]]:
            with self.assertRaises(ValueError):
                consensus(invalid, 2)

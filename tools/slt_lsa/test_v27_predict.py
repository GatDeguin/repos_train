"""Research inference tests with synthetic arrays or metadata only."""

from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from .v14_single import statistics
from .v27_predict import archived, certify, compact, decision, match, pinned, video


def scan():
    faces = [[[0.5, 0.4, 0.2, 0.3, 0.98]] for _ in range(32)]
    delta = [0.0] * 32
    return {
        "faces": faces,
        "delta": delta,
        "ok": True,
        "fps": 30.0,
        "video": "raw",
        **statistics(faces, delta),
    }


def record():
    return {
        "scan": scan(),
        "amount": 0,
        "n": 32,
        "fps": 30.0,
        "review": {"ok": True, "reason": "One subject."},
        "tracks": {"fixed": "a", "native": "b"},
    }


class TestV27Predict(TestCase):
    def test_reject_multiple_people(self):
        s = scan()
        s["faces"][18].append(s["faces"][18][0])
        with self.assertRaises(ValueError):
            certify(s, None)

    def test_reject_jump(self):
        s = scan()
        s["delta"][12] = 0.23
        with self.assertRaises(ValueError):
            certify(s, None)

    def test_reject_gap(self):
        s = scan()
        s["faces"][3:15] = [[] for _ in range(12)]
        with self.assertRaises(ValueError):
            certify(s, None)

    def test_verified_record(self):
        certify(scan(), record())
        certify(scan(), None)
        for field, val in [
            ("fps", 25.0),
            ("amount", 2),
            ("review", {"ok": False}),
            ("n", 30),
        ]:
            r = record()
            r[field] = val
            with self.assertRaises(ValueError):
                certify(scan(), r)

    def test_no_name_authentication(self):
        with self.assertRaises(ValueError):
            match([record()], "video", "unknown")
        with self.assertRaises(ValueError):
            match([record(), record()], "video", "raw")
        self.assertEqual(match([record()], "fixed", "a")["scan"]["video"], "raw")

    def test_bad_archive(self):
        f = Mock()
        f.read_bytes.return_value = b"unknown"
        with self.assertRaises(ValueError):
            archived(f, f, [record()])
        with self.assertRaises(ValueError):
            pinned(f, "00")

    def test_missing_file(self):
        with self.assertRaises(ValueError):
            video(Path("no/clip-here.txt"), None, True)

    def test_track_shape_and_coverage(self):
        x = np.zeros((76, 505), np.float16)
        x[:, 404:] = 1
        x[:, 0] = np.arange(76)
        y = compact(x, 76)
        self.assertEqual(y.shape, (32, 505))
        self.assertEqual(y[-1, 0], 75)
        for z in [x[:31], x.astype(np.float32), x[:, 1:], np.zeros_like(x)]:
            with self.assertRaises(ValueError):
                compact(z, len(z))
        x[6, 3] = np.nan
        with self.assertRaises(ValueError):
            compact(x, 76)

    def test_reject_hidden_channels(self):
        x = np.zeros((32, 505), np.float16)
        x[:, 404:] = 1
        for i in [202, 403, 404, 504]:
            y = x.copy()
            y[2, i] = 0.5
            with self.assertRaises(ValueError):
                compact(y, 32)

    def test_consensus(self):
        reader = Mock()
        reader.cut = 0.33
        for a, b, expected in [
            ("uno", "uno", "uno"),
            ("uno", "dos", None),
            ("uno", "", None),
            ("", "", None),
        ]:
            reader.read.side_effect = [(a, 0.5), (b, 0.55)]
            r = decision(reader, None, None)
            self.assertEqual(r["hypothesis"], expected)
            self.assertIsNone(r["subtitle"])
            self.assertFalse(r["release"])

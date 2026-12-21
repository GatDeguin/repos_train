"""Guard against separation of re-used segments and bootstrap unit mistakes."""

import unittest

from .corpus import sha
from .v12_components import grouped, validate_split


class GroupTests(unittest.TestCase):
    def test_resample_whole_groups(self):
        def row(n):
            return {"hits": n, "emitted": 1, "targets": 1}

        results = {
            "by_episode": {
                "real": {"a": row(1), "b": row(0), "c": row(1)},
                "v11": {"a": row(0), "b": row(1), "c": row(0)},
            },
            "vs": {"original": 1},
        }
        grouped(results, [{"episodes": ["a", "b"]}, {"episodes": ["c"]}])
        self.assertEqual(results["components"], 2)
        self.assertEqual(results["vs_by_episode"], {"original": 1})
        estimate = results["vs"]["v11"]
        self.assertAlmostEqual(estimate["gain"], 1 / 3)
        self.assertEqual(estimate["without"], {sha(b"a"): 1.0, sha(b"c"): 0.0})
        self.assertEqual(estimate["won"], 1)
        self.assertEqual(estimate["ties"], 1)

    def test_split_must_respect_every_group(self):
        episodes = []
        groups = []
        f = []
        for j, n in enumerate([1350, 1350, 1338, 1335, 1371]):
            names = [f"ep-{j}-{i}" for i in range(10)]
            episodes += names + [names[0]] * (n - 10)
            f += [j] * n
            hashed = [sha(name.encode()) for name in names]
            for subset in [hashed[:2], *[[k] for k in hashed[2:]]]:
                groups.append({"episodes": subset, "fold": j})
        keys = list(range(len(f)))
        s = {"components": groups, "fold": f, "keys": keys}
        self.assertEqual(validate_split(s, keys, episodes).tolist(), f)
        f[1], f[-1] = f[-1], f[1]
        with self.assertRaises(ValueError):
            validate_split(s, keys, episodes)

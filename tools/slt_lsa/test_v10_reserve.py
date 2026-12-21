"""Reference-only, synthetic checks for the end of the TEST reserve."""

import unittest

from .corpus import key
from .v10_reserve import gap, select


def row(n, text, *, start=2, stop=5, ep="show", split="test"):
    return {
        "id": f"{ep}_{n}",
        "text": text,
        "split": split,
        "video_ref": ep,
        "start": start,
        "end": stop,
        "fps": "25",
        "n_frames": str(round((stop - start) * 25)),
    }


class ReserveTests(unittest.TestCase):
    def test_without_duration_limits_or_marker_selection(self):
        source = row(1, "violeta", start=0, stop=1)
        x = row(2, "¿cuánto?", start=1.06, stop=1.90)
        y = row(3, "no me gusta", start=3, stop=25)
        z = row(4, "afuera", ep="other")
        rows = {r["id"]: r for r in (y, z, source, x)}
        result, flow = select(rows, [source])
        self.assertEqual(result, sorted([x, y, z], key=key))
        self.assertEqual(flow["test"], 4)
        self.assertEqual(flow["outside_history"], 3)
        self.assertEqual(flow["within_v8_duration_limits"], 1)
        self.assertAlmostEqual(gap(x, [source]), 0.06)

    def test_excluded_media_and_copied_phrases(self):
        phrase = "uno dos tres cuatro cinco seis siete ocho"
        rows = [
            row(0, phrase, split="train", ep="training"),
            row(1, "único", ep="previous"),
            row(2, "algo " + phrase, ep="repeated"),
            row(3, "Único.", ep="copy"),
            row(4, "solapado", ep="previous"),
            row(259, "reemisión", ep="noticias04042021"),
            row(3, "agua", ep="agua-como-tomar-conciencia-episodio"),
            row(5, "desarrollo", split="dev"),
        ]
        result, flow = select({r["id"]: r for r in rows}, [rows[1]])
        self.assertEqual(result, [])
        self.assertEqual(flow["after_water_and_rebroadcast_filter"], 3)

    def test_new_panel_self_overlap_fails(self):
        rows = [row(1, "árbol"), row(2, "caballo")]
        with self.assertRaisesRegex(ValueError, "overlap"):
            select({r["id"]: r for r in rows}, [])


if __name__ == "__main__":
    unittest.main()

"""Focused checks that private role/clip exports cannot land in Git."""
import tempfile
from pathlib import Path
import unittest

import t73_replay_reservations as audit


class PrivateDestinationTests(unittest.TestCase):
    def test_repository_path_is_rejected_before_reading_annotations(self):
        with self.assertRaisesRegex(ValueError, "outside the repository"):
            audit.main(["--annotations", "/does/not/exist", "--private-out", str(audit.REPO / "private")])

    def test_external_symlink_into_repository_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            link = Path(temporary) / "apparently-private"
            link.symlink_to(audit.REPO, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "outside the repository"):
                audit.private_directory(link / "roles")

    def test_external_directory_is_accepted(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "private-roles"
            self.assertEqual(audit.private_directory(target), target.resolve())

    def test_private_filename_symlink_into_repository_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            link = Path(temporary) / "roles.json"
            link.symlink_to(audit.REPO / "private-roles-must-not-be-created.json")
            with self.assertRaisesRegex(ValueError, "outside the repository"):
                audit.write_private_json(link, {"private": "fixture"})

    def test_wrong_annotation_digest_fails_before_selecting_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "annotations.csv"
            target.write_text("id,split\nexample,train\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "annotation digest mismatch"):
                audit.reconstruct(target)


if __name__ == "__main__":
    unittest.main()

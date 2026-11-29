import io
import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from src import prepare_data

from src.prepare_data import make_splits


class SplitTests(unittest.TestCase):
    def test_duplicates_cannot_cross_splits_and_test_is_preserved(self):
        records = [{"path": f"train/{label}/{index}.jpg", "label": label,
                    "digest": f"{label}-{index}"} for label in (0, 1) for index in range(20)]
        records += [{"path": "test/REAL/a.jpg", "label": 0, "digest": "0-0"},
                    {"path": "test/REAL/b.jpg", "label": 0, "digest": "0-0"},
                    {"path": "test/FAKE/a.jpg", "label": 1, "digest": "test-fake"},
                    {"path": "train/REAL/duplicate.jpg", "label": 0, "digest": "0-1"}]
        rows, audit = make_splits(records)
        self.assertEqual((rows, audit), make_splits(records))
        self.assertEqual(sum(row["split"] == "test" for row in rows), 3)
        hashes = {split: {row["digest"] for row in rows if row["split"] == split}
                  for split in ("train", "val", "test")}
        for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
            self.assertFalse(hashes[first] & hashes[second])
        self.assertEqual(audit["training_images_excluded_for_test_overlap"], 1)
        self.assertEqual(audit["additional_training_duplicates_excluded"], 1)
        self.assertEqual(audit["duplicates_within_official_test_retained"], 1)
        for split in ("train", "val", "test"):
            self.assertEqual({row["label"] for row in rows if row["split"] == split}, {0, 1})

    def test_insufficient_unique_data_is_rejected(self):
        with self.assertRaises(ValueError):
            make_splits([])


    def test_preparation_reuses_tracked_split_and_rejects_a_modified_manifest(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            counts = {"train/REAL": 3, "train/FAKE": 3, "test/REAL": 1, "test/FAKE": 1}
            with ZipFile(root / "archive.zip", "w") as archive:
                for color, (group, count) in enumerate(counts.items()):
                    for index in range(count):
                        buffer = io.BytesIO()
                        Image.new("RGB", (32, 32), (65 * color, 65 * index, 0)).save(buffer, "JPEG")
                        archive.writestr(f"{group}/{index}.jpg", buffer.getvalue())

            manifest = root / "splits/cifake.csv"
            audit = root / "splits/data_audit.json"
            with (patch.object(prepare_data, "ROOT", root),
                  patch.object(prepare_data, "EXPECTED_COUNTS", counts),
                  patch("sys.stdout", new_callable=io.StringIO)):
                prepare_data.main()
                record = json.loads(audit.read_text())
                record["python"] = "original Python version"
                audit.write_text(json.dumps(record))
                original = manifest.read_bytes(), audit.read_bytes()
                destination = root / "data/cifake"
                shutil.rmtree(destination)
                prepare_data.main()
                self.assertTrue((destination / "test/REAL/0.jpg").is_file())
                self.assertEqual((manifest.read_bytes(), audit.read_bytes()), original)

                shutil.rmtree(destination)
                manifest.write_bytes(original[0] + b"changed\n")
                with self.assertRaisesRegex(ValueError, "saved manifest/audit"):
                    prepare_data.main()
                self.assertFalse(destination.exists())
                self.assertFalse((root / "data/cifake.partial").exists())
                self.assertEqual(manifest.read_bytes(), original[0] + b"changed\n")


if __name__ == "__main__":
    unittest.main()

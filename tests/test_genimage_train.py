import csv
import io
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from src import train
from src.prepare_genimage import pixel_digest
from src.prepare_genimage_train import GENERATORS, prepare_training_sample


class GenImageTrainingTests(unittest.TestCase):
    def test_preparation_and_fold_training_use_disjoint_images(self):
        self.addCleanup(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with TemporaryDirectory() as folder:
            root = Path(folder)
            rng = random.Random(42)
            candidates = []
            for generator in GENERATORS:
                for label, category in enumerate(("nature", "ai")):
                    for index in range(8):
                        image = Image.frombytes("RGB", (40, 24), rng.randbytes(40 * 24 * 3))
                        buffer = io.BytesIO()
                        image.save(buffer, format="PNG")
                        candidates.append((f"{generator}/train/{category}/{index}.png", label, buffer.getvalue()))
            name, label, raw = candidates[1]
            candidates.insert(2, (name.replace("1.png", "copy.png"), label, raw))
            with Image.open(io.BytesIO(candidates[0][2])) as held_out:
                test_digest = pixel_digest(held_out)
            with patch("sys.stdout", new_callable=io.StringIO):
                audit = prepare_training_sample(root, candidates, set(), {test_digest}, per_group=6)
            self.assertEqual(audit["split_counts"], {"train": 80, "val": 16})
            self.assertEqual(audit["fold_counts"], {str(fold): 16 for fold in range(1, 6)})
            self.assertEqual(audit["excluded_candidates"], {"duplicate": 1, "test_or_cifake_overlap": 1})
            with (root / "splits/genimage_train.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len({row["digest"] for row in rows}), 96)
            self.assertNotIn(test_digest, {row["digest"] for row in rows})

            output = root / "run"
            argv = ["train.py", "--dataset", "genimage", "--model", "small-cnn-224", "--fold", "1",
                    "--device", "cpu", "--epochs", "1", "--batch-size", "8", "--threads", "2",
                    "--augment", "--output", str(output)]
            with (patch("src.train.ROOT", root), patch("sys.argv", argv),
                  patch("sys.stdout", new_callable=io.StringIO) as stdout):
                train.main()
            self.assertIn("training images: 64; validation images: 16", stdout.getvalue())
            metrics = json.loads((output / "fold_metrics.json").read_text())
            self.assertEqual((metrics["fold"], metrics["images"], metrics["selected_epoch"]), (1, 16, 1))
            checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
            self.assertEqual(checkpoint["config"]["data_audit"]["manifest_sha256"], audit["manifest_sha256"])
            self.assertIn("RandomCrop(size=(224, 224)", checkpoint["config"]["training_transform"])

    def test_benchmark_test_paths_are_rejected(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(ValueError, "Unexpected GenImage training path"):
                prepare_training_sample(root, [("ADM/val/ai/0.png", 1, b"")], set(), set(), per_group=6)
            self.assertFalse((root / "data/genimage-train.partial").exists())


if __name__ == "__main__":
    unittest.main()

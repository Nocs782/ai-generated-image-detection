"""Prepare a balanced train/validation pool from the upstream GenImage train split."""

import csv
import hashlib
import io
import json
import random
import shutil
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path, PurePosixPath

from PIL import Image

from .prepare_genimage import LABELS, cifake_pixel_hashes, pixel_digest


ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://huggingface.co/datasets/naatee/genimage-subset-9"
REVISION = "435d4bab5387e8dbd0746f6c63d34c7e8467818f"
SHARDS = tuple(f"train-{index:05d}-of-00054.parquet" for index in (2, 4, 6, 9, 16, 29, 36, 43, 50))
GENERATORS = ("ADM", "BigGAN", "Glide", "Midjourney", "stable_diffusion_v_1_4",
              "stable_diffusion_v_1_5", "VQDM", "wukong")
FOLD_COUNT = 5


def audited_rows(manifest: Path, audit_path: Path) -> tuple[list[dict[str, str]], dict]:
    """Check the manifest hash and count before returning rows for training."""
    audit = json.loads(audit_path.read_text())
    contents = manifest.read_bytes()
    if hashlib.sha256(contents).hexdigest() != audit["manifest_sha256"]:
        raise ValueError(f"Manifest differs from its audit: {manifest}")
    rows = list(csv.DictReader(io.StringIO(contents.decode())))
    if not rows or len(rows) != audit["selected_images"]:
        raise ValueError(f"Manifest count differs from its audit: {manifest}")
    return rows, audit


def training_candidates(directory: Path) -> Iterator[tuple[str, int, bytes]]:
    """Read the pinned GenImage training shards in their original order."""
    from pyarrow.parquet import ParquetFile

    for shard in SHARDS:
        print(f"Reading {shard}", flush=True)
        with ParquetFile(directory / shard) as parquet:
            for batch in parquet.iter_batches(batch_size=128, columns=["image_path", "image", "label", "split"]):
                for row in batch.to_pylist():
                    if row["split"] != "train":
                        raise ValueError(f"Unexpected source split: {row['image_path']}")
                    yield row["image_path"], row["label"], row["image"]["bytes"]


def prepare_training_sample(
    root: Path, candidates: Iterable[tuple[str, int, bytes]],
    cifake_hashes: set[str], test_hashes: set[str], per_group: int = 500, seed: int = 42,
) -> dict:
    """Extract the balanced training sample and create the five-fold partition."""
    if per_group < FOLD_COUNT + 1:
        raise ValueError("Each group needs at least one validation image and one per fold.")
    destination = root / "data/genimage-train"
    staging = destination.with_name("genimage-train.partial")
    manifest = root / "splits/genimage_train.csv"
    audit_path = root / "splits/genimage_train_audit.json"
    if destination.exists() or manifest.exists() != audit_path.exists():
        raise FileExistsError("GenImage training data or incomplete split records already exist.")
    staging.mkdir(parents=True)
    try:
        groups = {(generator, label): [] for generator in GENERATORS for label in (0, 1)}
        excluded = Counter()
        seen = {}
        remaining = len(groups) * per_group
        for name, label, raw in candidates:
            path = PurePosixPath(name)
            parts = path.parts
            if (len(parts) != 4 or parts[1] != "train" or parts[2] not in LABELS
                    or LABELS[parts[2]] != label or parts[0] not in GENERATORS
                    or path.suffix.lower() not in (".png", ".jpg", ".jpeg")
                    or path.as_posix() != name or "\\" in name or ".." in parts):
                raise ValueError(f"Unexpected GenImage training path or label: {name}")
            group = groups[(parts[0], label)]
            if len(group) == per_group:
                continue
            with Image.open(io.BytesIO(raw)) as source:
                image = source.convert("RGB")
                digest = pixel_digest(image)
                digest_32 = pixel_digest(image.resize((32, 32), Image.Resampling.BICUBIC))
            if digest in test_hashes or digest in cifake_hashes or digest_32 in cifake_hashes:
                excluded["test_or_cifake_overlap"] += 1
                continue
            if digest in seen:
                if seen[digest] != label:
                    raise ValueError(f"Duplicate GenImage pixels have conflicting labels: {name}")
                excluded["duplicate"] += 1
                continue
            target = staging / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                handle.write(raw)
            group.append(dict(path=name, label=label, generator=parts[0], digest=digest))
            seen[digest] = label
            remaining -= 1
            if len(group) == per_group:
                print(f"Selected {per_group} images: {parts[0]}, label {label}", flush=True)
            if not remaining:
                break
        if remaining:
            counts = {group: len(rows) for group, rows in groups.items() if len(rows) < per_group}
            raise ValueError(f"Insufficient unique GenImage training images: {counts}")

        rng = random.Random(seed)
        validation_count = max(1, per_group // 10)
        for rows in groups.values():
            rng.shuffle(rows)
            for index, row in enumerate(rows):
                row["split"] = "val" if index < validation_count else "train"
                row["fold"] = 0 if row["split"] == "val" else 1 + (index - validation_count) % FOLD_COUNT
        rows = sorted((row for group in groups.values() for row in group), key=lambda row: row["path"])
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=("path", "label", "generator", "digest", "split", "fold"),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        contents = buffer.getvalue()
        audit = {
            "dataset": "GenImage training sample", "source": SOURCE, "source_revision": REVISION,
            "source_shards": list(SHARDS), "seed": seed, "selected_images": len(rows),
            "images_per_class_per_generator": per_group, "validation_images_per_group": validation_count,
            "folds": FOLD_COUNT, "split_counts": dict(Counter(row["split"] for row in rows)),
            "fold_counts": dict(sorted(Counter(str(row["fold"]) for row in rows if row["split"] == "train").items())),
            "excluded_candidates": dict(excluded), "genimage_test_reference_images": len(test_hashes),
            "cifake_reference_images": len(cifake_hashes),
            "manifest_sha256": hashlib.sha256(contents.encode()).hexdigest(),
        }
        if manifest.exists():
            if manifest.read_text() != contents or json.loads(audit_path.read_text()) != audit:
                raise ValueError("Regenerated GenImage sample differs from its saved manifest/audit.")
        else:
            manifest.parent.mkdir(parents=True, exist_ok=True)
            with manifest.open("x", newline="") as handle:
                handle.write(contents)
            with audit_path.open("x") as handle:
                handle.write(json.dumps(audit, indent=2) + "\n")
        staging.rename(destination)
        return audit
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main() -> None:
    directory = ROOT / "data/downloads/genimage-train"
    missing = [name for name in SHARDS if not (directory / name).is_file()]
    if missing:
        raise SystemExit(f"Missing GenImage training shards in {directory}: {', '.join(missing)}")
    test_rows, _ = audited_rows(ROOT / "splits/genimage.csv", ROOT / "splits/genimage_audit.json")
    test_hashes = {row["digest"] for row in test_rows}
    cifake_hashes = cifake_pixel_hashes(ROOT / "archive.zip")
    candidates = training_candidates(directory)
    audit = prepare_training_sample(ROOT, candidates, cifake_hashes, test_hashes)
    print(f"Prepared {audit['selected_images']:,} GenImage images across eight generators.")


if __name__ == "__main__":
    main()

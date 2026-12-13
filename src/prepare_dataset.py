"""Organize raw ISL A-Z images into deterministic 80/10/10 train/val/test splits."""

import json
import random
import shutil
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw_isl" / "data" / "train"
OUT_DIR = PROJECT_ROOT / "data" / "isl_dataset"
SUMMARY_PATH = PROJECT_ROOT / "data" / "dataset_summary.json"

CLASSES = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
SEED = 42
SPLITS = {"train": 0.80, "val": 0.10, "test": 0.10}


def prepare_splits() -> None:
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {RAW_DIR}")

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    rng = random.Random(SEED)
    summary = {"seed": SEED, "classes": CLASSES, "splits": {}, "total_images": 0}
    split_totals = {s: 0 for s in SPLITS}

    for cls in CLASSES:
        cls_src = RAW_DIR / cls
        if not cls_src.exists():
            raise FileNotFoundError(f"Missing class folder: {cls_src}")

        files = sorted(
            [p for p in cls_src.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        )
        rng.shuffle(files)

        n = len(files)
        n_train = int(n * SPLITS["train"])
        n_val = int(n * SPLITS["val"])

        split_map = {
            "train": files[:n_train],
            "val": files[n_train : n_train + n_val],
            "test": files[n_train + n_val :],
        }

        for split_name, split_files in split_map.items():
            dest_dir = OUT_DIR / split_name / cls
            dest_dir.mkdir(parents=True, exist_ok=True)
            copied = 0
            for src_file in split_files:
                try:
                    with Image.open(src_file) as img:
                        img.verify()
                    shutil.copy2(src_file, dest_dir / src_file.name)
                    copied += 1
                except Exception as exc:
                    print(f"Skipping corrupted image {src_file}: {exc}")
            split_totals[split_name] += copied

    summary["splits"] = split_totals
    summary["total_images"] = sum(split_totals.values())
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Prepared {summary['total_images']} images across {len(CLASSES)} classes: {split_totals}")


if __name__ == "__main__":
    prepare_splits()

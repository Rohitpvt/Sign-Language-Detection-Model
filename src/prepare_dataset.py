"""Organize 2-handed ISL + 1-handed ASL A-Z images into deterministic train/val/test splits."""

import json
import random
import shutil
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ISL_RAW_DIR = PROJECT_ROOT / "data" / "raw_isl" / "data" / "train"
ASL_RAW_DIR = PROJECT_ROOT / "data" / "external_isl_2" / "Dataset"
OUT_DIR = PROJECT_ROOT / "data" / "unified_dataset"
SUMMARY_PATH = PROJECT_ROOT / "data" / "dataset_summary.json"

CLASSES = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
SEED = 42
ISL_SPLITS = {"train": 0.80, "val": 0.10, "test": 0.10}
ASL_TRAIN_OVERSAMPLE = 30  # Balance 1-handed ASL (~150/class) alongside 2-handed ISL (480/class)


def copy_verified(src_file: Path, dest_file: Path) -> bool:
    try:
        with Image.open(src_file) as img:
            img.verify()
        shutil.copy2(src_file, dest_file)
        return True
    except Exception as exc:
        print(f"Skipping corrupted image {src_file}: {exc}")
        return False


def prepare_splits() -> None:
    if not ISL_RAW_DIR.exists():
        raise FileNotFoundError(f"ISL raw dataset directory not found: {ISL_RAW_DIR}")

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    rng = random.Random(SEED)
    summary = {"seed": SEED, "classes": CLASSES, "splits": {}, "total_images": 0, "includes_asl": ASL_RAW_DIR.exists()}
    split_totals = {"train": 0, "val": 0, "test": 0}

    for cls in CLASSES:
        # 1. 2-handed ISL images
        cls_src = ISL_RAW_DIR / cls
        files = sorted(
            [p for p in cls_src.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        )
        rng.shuffle(files)

        n = len(files)
        n_train = int(n * ISL_SPLITS["train"])
        n_val = int(n * ISL_SPLITS["val"])

        isl_map = {
            "train": files[:n_train],
            "val": files[n_train : n_train + n_val],
            "test": files[n_train + n_val :],
        }

        for split_name, split_files in isl_map.items():
            dest_dir = OUT_DIR / split_name / cls
            dest_dir.mkdir(parents=True, exist_ok=True)
            for src_file in split_files:
                if copy_verified(src_file, dest_dir / f"isl_{src_file.name}"):
                    split_totals[split_name] += 1

        # 2. 1-handed ASL images (5 train oversampled, 1 val, 2 test)
        asl_orig = ASL_RAW_DIR / cls / "Original"
        if asl_orig.exists():
            asl_files = sorted(
                [p for p in asl_orig.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
            )
            rng.shuffle(asl_files)
            asl_train = asl_files[:5]
            asl_val = asl_files[5:6]
            asl_test = asl_files[6:]

            for src_file in asl_train:
                dest_dir = OUT_DIR / "train" / cls
                for rep in range(ASL_TRAIN_OVERSAMPLE):
                    if copy_verified(src_file, dest_dir / f"asl_r{rep:02d}_{src_file.name}"):
                        split_totals["train"] += 1
            for src_file in asl_val:
                if copy_verified(src_file, OUT_DIR / "val" / cls / f"asl_{src_file.name}"):
                    split_totals["val"] += 1
            for src_file in asl_test:
                if copy_verified(src_file, OUT_DIR / "test" / cls / f"asl_{src_file.name}"):
                    split_totals["test"] += 1

    summary["splits"] = split_totals
    summary["total_images"] = sum(split_totals.values())
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Prepared {summary['total_images']} unified ISL+ASL images across {len(CLASSES)} classes: {split_totals}")


if __name__ == "__main__":
    prepare_splits()

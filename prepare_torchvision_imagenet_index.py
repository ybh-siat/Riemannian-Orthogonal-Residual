#!/usr/bin/env python3
from __future__ import annotations

import os
import pickle
import time
from pathlib import Path

from torchvision.datasets import ImageFolder


EXPECTED = {
    "train": 1_281_167,
    "val": 50_000,
}


def build(split_root: Path, output_file: Path):
    start = time.time()
    print(f"[SCAN] {split_root}", flush=True)

    dataset = ImageFolder(str(split_root))
    elapsed = time.time() - start

    print(
        f"[SCAN OK] split={split_root.name}, "
        f"samples={len(dataset)}, classes={len(dataset.classes)}, "
        f"time={elapsed:.1f}s",
        flush=True,
    )

    if len(dataset) != EXPECTED[split_root.name]:
        raise RuntimeError(
            f"Unexpected {split_root.name} size: {len(dataset)}"
        )
    if len(dataset.classes) != 1000:
        raise RuntimeError(
            f"Unexpected class count: {len(dataset.classes)}"
        )

    metadata = {
        "root": str(split_root.resolve()),
        "classes": dataset.classes,
        "class_to_idx": dataset.class_to_idx,
        "samples": dataset.samples,
        "targets": dataset.targets,
        "extensions": dataset.extensions,
    }

    output_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_file.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(
            metadata,
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    temporary.replace(output_file)

    print(
        f"[WRITE OK] {output_file} "
        f"({output_file.stat().st_size / 1024**2:.1f} MiB)",
        flush=True,
    )
    return metadata


def main():
    data_root_str = os.environ.get("LOCAL_IMAGENET_ROOT")
    index_root_str = os.environ.get("TORCHVISION_IMAGENET_INDEX")

    if not data_root_str:
        raise RuntimeError(
            "LOCAL_IMAGENET_ROOT is not set. "
            "Please set it to the ImageNet CLS-LOC directory."
        )

    if not index_root_str:
        raise RuntimeError(
            "TORCHVISION_IMAGENET_INDEX is not set. "
            "Please set it to the output index directory."
        )

    data_root = Path(data_root_str).expanduser().resolve()
    index_root = Path(index_root_str).expanduser().resolve()

    train_root = data_root / "train"
    val_root = data_root / "val"

    if not train_root.is_dir():
        raise FileNotFoundError(f"ImageNet training directory not found: {train_root}")

    if not val_root.is_dir():
        raise FileNotFoundError(f"ImageNet validation directory not found: {val_root}")

    index_root.mkdir(parents=True, exist_ok=True)

    train = build(train_root, index_root / "train.pkl")
    val = build(val_root, index_root / "val.pkl")

    if train["class_to_idx"] != val["class_to_idx"]:
        raise RuntimeError("Train and val class mappings differ.")

    print("[OK] torchvision ImageFolder index is ready.", flush=True)


if __name__ == "__main__":
    main()

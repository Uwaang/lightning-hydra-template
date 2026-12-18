from pathlib import Path

import pytest
import torch
from PIL import Image

from src.data.coco8_datamodule import Coco8DataModule, Coco8Dataset, detection_collate


def write_sample(root: Path, split: str, stem: str, labels: str) -> None:
    images, targets = (root / kind / split for kind in ("images", "labels"))
    for directory in (images, targets):
        directory.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (100, 50)).save(images / f"{stem}.jpg")
    (targets / f"{stem}.txt").write_text(labels)


def test_coco8_converts_boxes_and_keeps_empty_images(tmp_path: Path) -> None:
    write_sample(tmp_path, "train", "1", "0 0.5 0.5 0.4 0.2\n11 0.2 0.2 0.2 0.2\n")
    write_sample(tmp_path, "train", "2", "")
    samples = Coco8Dataset(tmp_path, "train")
    images, targets = detection_collate([samples[0], samples[1]])
    assert images[0].shape == (3, 50, 100)
    torch.testing.assert_close(targets[0]["boxes"][0], torch.tensor([30.0, 20.0, 70.0, 30.0]))
    assert targets[0]["labels"].tolist() == [1, 13]
    assert targets[1]["boxes"].shape == (0, 4)
    assert targets[1]["labels"].shape == (0,)


def test_coco8_rejects_split_overlap(tmp_path: Path) -> None:
    for split in ("train", "val"):
        write_sample(tmp_path, split, "1", "")
    with pytest.raises(ValueError, match="overlap"):
        Coco8DataModule(str(tmp_path)).setup()

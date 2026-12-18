from pathlib import Path

import lightning as L
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights
from torchvision.transforms.functional import pil_to_tensor

CATEGORIES = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT.meta["categories"]
COCO_LABELS = [i for i, name in enumerate(CATEGORIES) if i > 0 and name != "N/A"]
assert len(COCO_LABELS) == 80


def detection_collate(batch):
    return tuple(zip(*batch, strict=True))


class Coco8Dataset(Dataset):
    def __init__(self, root: Path, split: str) -> None:
        self.images = sorted((root / "images" / split).glob("*.jpg"))
        self.labels = root / "labels" / split
        if not self.images:
            raise ValueError(f"No images in COCO8 split {split}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        path = self.images[index]
        with Image.open(path) as image:
            image = pil_to_tensor(image.convert("RGB")).float().div_(255)
        _, h, w = image.shape
        boxes, labels = [], []
        rows = (self.labels / f"{path.stem}.txt").read_text().splitlines()
        for row in rows:
            if not row.strip():
                continue
            cls, cx, cy, bw, bh = row.split()
            cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
            x1, x2 = [min(w, max(0, v * w)) for v in (cx - bw / 2, cx + bw / 2)]
            y1, y2 = [min(h, max(0, v * h)) for v in (cy - bh / 2, cy + bh / 2)]
            if x1 >= x2 or y1 >= y2:
                raise ValueError(f"Degenerate box in {path.name}: {row}")
            labels.append(COCO_LABELS[int(cls)])
            boxes.append((x1, y1, x2, y2))
        return image, {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor(int(path.stem)),
        }


class Coco8DataModule(L.LightningDataModule):
    def __init__(self, data_dir: str, batch_size: int = 2):
        super().__init__()
        self.root = Path(data_dir)
        self.batch_size = batch_size

    def setup(self, stage=None):
        self.train_data = Coco8Dataset(self.root, "train")
        self.val_data = Coco8Dataset(self.root, "val")
        if {p.stem for p in self.train_data.images} & {p.stem for p in self.val_data.images}:
            raise ValueError("COCO8 train/val image IDs overlap")

    def train_dataloader(self):
        return DataLoader(
            self.train_data,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=True,
            collate_fn=detection_collate,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_data,
            batch_size=self.batch_size,
            collate_fn=detection_collate,
        )

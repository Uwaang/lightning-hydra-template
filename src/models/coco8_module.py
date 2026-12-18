from pathlib import Path

import lightning as L
import torch
from PIL import Image, ImageDraw
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.transforms.functional import to_pil_image

from src.data.coco8_datamodule import CATEGORIES


class Coco8SSDModule(L.LightningModule):
    def __init__(self, lr: float = 0.0001):
        super().__init__()
        self.save_hyperparameters()
        self.net = ssdlite320_mobilenet_v3_large(
            weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        )
        self.box_ap = MeanAveragePrecision(box_format="xyxy", compute_on_cpu=True)

    def training_step(self, batch, batch_idx):
        images, targets = batch
        targets = list(targets)
        losses = self.net(list(images), targets)
        loss = sum(losses.values())
        self.log("train/loss", loss, on_step=False, on_epoch=True, batch_size=len(images))
        return loss

    def on_validation_epoch_start(self):
        self.box_ap.reset()

    def validation_step(self, batch, batch_idx):
        images, targets = batch
        preds = self.net(list(images))
        self.box_ap.update(
            [{k: pred[k].cpu() for k in ("boxes", "scores", "labels")} for pred in preds],
            [{k: target[k].cpu() for k in ("boxes", "labels")} for target in targets],
        )
        if not self.trainer.sanity_checking and self.trainer.is_global_zero:
            for image, target, pred in zip(images, targets, preds, strict=True):
                self._save_overlay(image, target, pred)

    def on_validation_epoch_end(self):
        metrics = self.box_ap.compute()
        self.log_dict({f"val/{k}": metrics[k] for k in ("map", "map_50", "map_small", "mar_100")})
        self.box_ap.reset()

    def _save_overlay(self, image, target, pred):
        base = to_pil_image(image.cpu())
        w, h = base.size
        canvas = Image.new("RGB", (w * 2, h + 25), "#202020")
        canvas.paste(base, (0, 25))
        canvas.paste(base, (w, 25))
        draw = ImageDraw.Draw(canvas)
        draw.text((5, 4), "Ground truth", fill="white")
        draw.text((w + 5, 4), "Prediction (score >= 0.25, up to 15)", fill="white")
        for group, x_offset, color in ((target, 0, "#00ff88"), (pred, w, "#ffa640")):
            scores = group.get("scores")
            for i, (box, label) in enumerate(zip(group["boxes"], group["labels"], strict=True)):
                score = float(scores[i]) if scores is not None else None
                if score is not None and (score < 0.25 or i >= 15):
                    continue
                x1, y1, x2, y2 = box.tolist()
                xy = (x1 + x_offset, y1 + 25, x2 + x_offset, y2 + 25)
                draw.rectangle(xy, outline=color, width=2)
                name = CATEGORIES[int(label)]
                draw.text(
                    (xy[0] + 2, xy[1] + 2),
                    name if score is None else f"{name} {score:.2f}",
                    fill=color,
                    stroke_width=1,
                    stroke_fill="black",
                )
        out = Path(self.trainer.default_root_dir) / "reports" / "images" / "box_overlay"
        out.mkdir(parents=True, exist_ok=True)
        canvas.save(out / f"{int(target['image_id']):012d}.png")

    def configure_optimizers(self):
        return torch.optim.AdamW(self.net.parameters(), lr=self.hparams.lr)

import argparse
import hashlib
import json
import os
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.loggers import MLFlowLogger
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, TensorDataset

from src.models import tlca_pilot as s
from src.utils.monitoring_utils import ResearchMonitorCallback


class OriginalBatches:
    """Recreate the original CPU randperm batches without consuming the model RNG."""

    def __init__(self, generator, size):
        self.generator = generator
        self.size = size

    def __iter__(self):
        for batch in torch.randperm(self.size, generator=self.generator).split(3):
            yield batch.tolist()

    def __len__(self):
        return (self.size + 2) // 3


class TLCA(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.net = s.Net()
        self.values = []

    def training_step(self, batch, _index):
        image, target = batch
        val, (pos, neg, box, lamp) = s.loss(self.net(image), target)
        self.values.append((pos + neg + 2 * box + lamp, pos + neg, box, lamp))
        self.log("train/loss", val, on_step=False, on_epoch=True, batch_size=len(image))
        return val

    def on_train_epoch_end(self):
        ep = self.current_epoch + 1
        metrics = {
            f"train/{key}_by_epoch": sum(values) / len(self.values)
            for key, values in zip(("loss", "objectness", "box", "lamp"), zip(*self.values))
        }
        self.logger.log_metrics(metrics, step=ep)
        self.values.clear()

    def configure_optimizers(self):
        return torch.optim.AdamW(self.net.parameters(), lr=0.002)


def load_set(rows):
    return [(*s.load(r), r) for r in rows]


@torch.inference_mode()
def save_overlays(net, items, output: Path):
    out = output / "overlays"
    out.mkdir()
    for k, (image, _, boxes, _, _) in enumerate(items, 1):
        rgb = (image.permute(1, 2, 0) * 255).round().byte().numpy()
        base = Image.fromarray(rgb).resize((640, 320))
        canvas = Image.new("RGB", (1280, 346), "#202020")
        canvas.paste(base, (0, 26))
        canvas.paste(base, (640, 26))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 6), "Labeled boxes", fill="white")
        draw.text((648, 6), "Model proposals (objectness >= 0.50, top 5)", fill="white")
        p = net(image[None].to(next(net.parameters()).device))[0].cpu()
        obj = p[0].sigmoid()
        keep = (obj >= 0.5) & (
            obj == torch.nn.functional.max_pool2d(obj[None, None], 3, 1, 1)[0, 0]
        )
        cand = sorted(
            [(float(obj[j, i]), int(j), int(i)) for j, i in keep.nonzero()], reverse=True
        )[:5]
        for boxes_and_text, shift, color in (
            ([(b["xyxy"], "") for b in boxes.values()], 0, "#00ff88"),
            (
                [(s.decode(p[:, j, i], i, j), f"{score:.2f}") for score, j, i in cand],
                640,
                "#ffa640",
            ),
        ):
            for (x0, y0, x1, y1), label in boxes_and_text:
                rect = [shift + max(0, min(639, x - 320)) for x in (x0, x1)]
                yy = [26 + max(0, min(319, y * 320 / 360)) for y in (y0, y1)]
                draw.rectangle((rect[0], yy[0], rect[1], yy[1]), outline=color, width=2)
                if label:
                    draw.text((rect[0], yy[0] - 12), label, fill=color, stroke_width=1)
        canvas.save(out / f"heldout-{k:02d}.png")
    return out


def main():
    parser = argparse.ArgumentParser(description="Run a local-only TLCA detector pilot")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tracking-db", type=Path, required=True)
    parser.add_argument("--reference-weights", type=Path)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    manifest = args.manifest.resolve(strict=True)
    output = args.output.resolve()
    tracking_db = args.tracking_db.resolve()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(401)
    torch.use_deterministic_algorithms(True)
    s.check()
    manifest_bytes = manifest.read_bytes()
    rows = json.loads(manifest_bytes)
    for row in rows:
        row["image"] = str(manifest.parent / row["image"])
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    if not train or not test:
        parser.error("manifest must contain nonempty train and test splits")
    if {r["clip"] for r in train} & {r["clip"] for r in test}:
        parser.error("train and test clips overlap")
    samples = load_set(train)
    x = torch.stack([v[0] for v in samples])
    t = torch.stack([v[1] for v in samples])
    if not (t[:, 0] == 1).flatten(1).any(dim=1).all():
        parser.error("each pilot training image must have an annotated box inside the ROI")
    output.mkdir(parents=True, exist_ok=False)
    tracking_db.parent.mkdir(parents=True, exist_ok=True)
    m = TLCA()
    rng = torch.Generator()
    rng.set_state(torch.get_rng_state())
    loader = DataLoader(
        TensorDataset(x, t),
        batch_sampler=OriginalBatches(rng, len(x)),
        generator=torch.Generator().manual_seed(1),
    )
    logger = MLFlowLogger(
        experiment_name="TLCA-Private-Smoke",
        run_name=output.name,
        tracking_uri=f"sqlite:///{tracking_db}",
        artifact_location=str(output / "mlflow-artifacts"),
    )
    logger.log_hyperparams(
        {
            "train_frames": len(train),
            "heldout_frames": len(test),
            "heads": 9,
            "roi": list(s.ROI),
            "input_size": list(s.SHAPE),
            "seed": 401,
            "epochs": args.epochs,
            "body_objectness_threshold": 0.5,
            "body_iou_threshold": 0.5,
            "top_k": 5,
            "supervised_positive_cells": int((t[:, 0] == 1).sum()),
            "supervised_within_box_noncenters": int((t[:, 0] == 0).sum()),
            "unlabeled_cells_ignored": int((t[:, 0] == -1).sum()),
            "data_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "scope": "local, partially annotated pilot; no AP estimate",
        }
    )
    trainer = L.Trainer(
        accelerator=args.device,
        devices=1,
        max_epochs=args.epochs,
        deterministic=True,
        logger=logger,
        callbacks=[ResearchMonitorCallback(log_epoch_time=True, log_system_metrics=False)],
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        log_every_n_steps=1,
        default_root_dir=str(output),
    )
    trainer.fit(m, train_dataloaders=loader)
    assert trainer.global_step == args.epochs * len(loader)
    m = m.to("cuda" if args.device == "gpu" else "cpu").eval()
    heldout = load_set(test)
    train_r = s.assess(m.net, samples)
    heldout_r = s.assess(m.net, heldout)
    weights = {k: v.cpu() for k, v in m.net.state_dict().items()}
    exact = None
    if args.reference_weights:
        reference = torch.load(args.reference_weights, map_location="cpu", weights_only=True)
        exact = weights.keys() == reference.keys() and all(
            torch.equal(v, reference[k]) for k, v in weights.items()
        )
    torch.save(weights, output / "weights.pt")
    report = {"train": train_r, "heldout": heldout_r, "prior_weights_exact": exact}
    (output / "result.json").write_text(json.dumps(report, indent=2))
    vals = {}
    for split, r in [("train", train_r), ("heldout", heldout_r)]:
        vals.update(
            {
                f"{split}/matched_boxes": r["matched"],
                f"{split}/labeled_boxes": r["GT_count"],
                f"{split}/labeled_box_recall_at_0_5": r["matched"] / max(1, r["GT_count"]),
                f"{split}/gt_cell_iou_diagnostic": r["avg_GT_anchor_iou"],
            }
        )
    logger.log_metrics(vals, step=args.epochs)
    overlays = save_overlays(m.net, heldout, output)
    for item in overlays.iterdir():
        logger.experiment.log_artifact(
            logger.run_id, str(item), artifact_path="reports/heldout_box_overlay"
        )
    print(
        json.dumps(
            {
                "experiment": logger.experiment_id,
                "run": logger.run_id,
                "gpu": torch.cuda.get_device_name(0) if args.device == "gpu" else None,
                "exact_reference_weights": exact,
                "metrics": vals,
                "overlay_count": len(list(overlays.iterdir())),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

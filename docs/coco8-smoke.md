# COCO8 object detection smoke test

This example validates the data loader, train/validation loop, box metrics, and
MLflow artifacts. It uses a TorchVision COCO-pretrained SSDLite MobileNetV3
detector and four training plus four validation images from COCO train2017.
These images are from the detector's pretraining corpus, so the validation
scores are **not an independent benchmark**. No images or model weights are
tracked by Git.

1. Download [COCO8](https://docs.ultralytics.com/datasets/detect/coco8/) and
   unpack it to `data/coco8` (containing `images/{train,val}` and
   `labels/{train,val}`). You can also override `data.data_dir`.
2. In the template environment, install `mlflow` (the `tracking` extra) and
   `pycocotools`. For example, in the default CPU environment:

   ```sh
   uv sync --extra tracking
   uv pip install --python .venv/bin/python pycocotools
   .venv/bin/python src/train.py experiment=coco8_ssd trainer=cpu logger=mlflow
   ```

   Run the same training command with `trainer=gpu` from a CUDA-enabled
   environment that has matching CUDA builds of PyTorch and TorchVision.
   Do not run the CPU-locked sync over an existing CUDA installation.
   TorchVision downloads the initialization weights on the first run.
3. Launch `mlflow ui --backend-store-uri sqlite:///logs/mlflow/mlflow.db`
   from the same environment with the repository as the working directory.
   The `val/map_by_epoch` series uses one-based epoch numbers. Under
   **Artifacts → reports → images → box_overlay**, each file compares the
   ground truth (left) with the final-epoch predictions (right). The visual
   threshold is only for display, not for calculating mAP.

This is a conventional one-class-per-box example. It does not implement
per-box multi-label attributes, partially annotated scenes, or video splitting.

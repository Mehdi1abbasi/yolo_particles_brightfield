"""
02_train_and_evaluate_yolo.py
-----------------------------
Fine-tunes YOLO11m on annotated blood-flow particle images and 
evaluates performance metrics across confidence thresholds and unseen test sets.

Author: Mehdi Abbasi
Project: Margination of Rigid Particles in Biomimetic Microvascular Networks
"""

import os
from pathlib import Path
import torch
from ultralytics import YOLO

# ================= Configuration =================
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
RUNS_DIR = BASE_DIR / "runs"

# Hardware configuration
DEVICE = 0 if torch.cuda.is_available() else "cpu"
EPOCHS = 200
IMAGE_SIZE = 1280
BATCH_SIZE = 8
# =================================================

def create_yaml_config():
    """Generates the data.yaml file required by YOLO."""
    yaml_content = f"""path: {DATASET_DIR.as_posix()}
train: train/images
val: valid/images
test: test/images
nc: 1
names: ['particle']
"""
    yaml_path = DATASET_DIR / "data.yaml"
    yaml_path.write_text(yaml_content)
    print(f"Configuration written to {yaml_path}")
    return yaml_path

def main():
    print(f"PyTorch Version : {torch.__version__}")
    print(f"Compute Device  : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    yaml_path = create_yaml_config()

    # 1. Initialize YOLO11m pretrained weights
    model = YOLO("yolo11m.pt")

    # 2. Train with hyperparameters optimized for small/dense particles
    print("\n--- Starting Training ---")
    results = model.train(
        data         = str(yaml_path),
        epochs       = EPOCHS,
        imgsz        = IMAGE_SIZE,
        batch        = BATCH_SIZE,
        device       = DEVICE,
        workers      = 4,
        amp          = False,         # Set to True if mixed precision is preferred
        
        # --- Loss tuning for small objects ---
        box          = 8.5,           # Stronger box loss penalty for tight bounding boxes
        cls          = 0.5,           # Lower classification weight (single-class setup)
        dfl          = 1.5,           # Distribution Focal Loss for sub-pixel boundary precision
        max_det      = 3000,          # High limit for crowded particle fields
        
        # --- Augmentations tailored for rotational-invariant spheres ---
        mosaic       = 1.0,           
        close_mosaic = 25,            # Disable mosaic in final 25 epochs to stabilize edges
        copy_paste   = 0.3,           
        scale        = 0.4,           
        fliplr       = 0.5,           
        flipud       = 0.5,           
        degrees      = 180.0,         # Full rotational invariance for spherical particles
        
        # --- Optimizer ---
        optimizer    = "AdamW",
        lr0          = 1e-3,
        lrf          = 1e-2,
        weight_decay = 5e-4,
        cos_lr       = True,
        
        # --- Logging ---
        project      = str(RUNS_DIR),
        name         = "particle_detector_yolo11m",
        exist_ok     = True,
        plots        = True
    )

    # 3. Load best weights for post-training evaluation
    best_weights = RUNS_DIR / "particle_detector_yolo11m" / "weights" / "best.pt"
    best_model = YOLO(str(best_weights))

    print("\n--- Evaluating Validation Set at Different Confidence Thresholds ---")
    for conf_thresh in [0.20, 0.25, 0.35, 0.45]:
        val_metrics = best_model.val(
            data    = str(yaml_path),
            split   = "val",
            imgsz   = IMAGE_SIZE,
            device  = DEVICE,
            conf    = conf_thresh,
            verbose = False
        )
        print(f"Conf: {conf_thresh:.2f} | Precision: {val_metrics.box.mp:.3f} | Recall: {val_metrics.box.mr:.3f} | mAP@50: {val_metrics.box.map50:.3f}")

    # 4. Final evaluation on strictly unseen TEST set
    print("\n--- Final Test Set Evaluation ---")
    test_metrics = best_model.val(
        data    = str(yaml_path),
        split   = "test",
        imgsz   = IMAGE_SIZE,
        device  = DEVICE,
        conf    = 0.40,
        max_det = 3000
    )
    
    print("\n================ FINAL TEST SET METRICS ================")
    print(f"Test Precision : {test_metrics.box.mp:.4f}")
    print(f"Test Recall    : {test_metrics.box.mr:.4f}")
    print(f"Test mAP@0.50  : {test_metrics.box.map50:.4f}")
    print(f"Test mAP@0.5:0.95 : {test_metrics.box.map:.4f}")
    print("========================================================")

if __name__ == "__main__":
    main()

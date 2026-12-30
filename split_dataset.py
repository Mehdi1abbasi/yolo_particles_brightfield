"""
01_split_dataset.py
-------------------
Splits raw annotated microfluidic images and YOLO label txt files 
into reproducible Train (75%), Validation (15%), and Test (10%) sets.

Author: Mehdi Abbasi
Project: Margination of Rigid Particles in Biomimetic Microvascular Networks
"""

import os
import random
import shutil
from pathlib import Path

# ================= Configuration =================
RANDOM_SEED = 42
TRAIN_RATIO = 0.75
VAL_RATIO   = 0.15
TEST_RATIO  = 0.10

# Base directory for the dataset (relative to script location)
BASE_DIR = Path(__file__).resolve().parent / "dataset/images_labels"
RAW_IMG_DIR = BASE_DIR / "images"
RAW_LBL_DIR = BASE_DIR / "labels"
# =================================================

def split_dataset():
    random.seed(RANDOM_SEED)
    
    # Supported image extensions
    valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
    images = sorted([p for p in RAW_IMG_DIR.iterdir() if p.suffix.lower() in valid_exts])
    
    if not images:
        raise FileNotFoundError(f"No images found in {RAW_IMG_DIR}. Please place your images there.")
        
    random.shuffle(images)
    total_imgs = len(images)
    print(f"Total images found: {total_imgs}")

    # Calculate split indices
    train_end = int(TRAIN_RATIO * total_imgs)
    val_end = train_end + int(VAL_RATIO * total_imgs)

    splits = {
        "../dataset_split/train": images[:train_end],
        "../dataset_split/valid": images[train_end:val_end],
        "../dataset_split/test":  images[val_end:]
    }

    # Create directories and move files
    for split_name, file_list in splits.items():
        img_dest = BASE_DIR / split_name / "images"
        lbl_dest = BASE_DIR / split_name / "labels"
        img_dest.mkdir(parents=True, exist_ok=True)
        lbl_dest.mkdir(parents=True, exist_ok=True)

        for img_path in file_list:
            lbl_path = RAW_LBL_DIR / (img_path.stem + ".txt")
            
            # Copy image
            shutil.copy(str(img_path), str(img_dest / img_path.name))
            
            # Copy label if exists
            if lbl_path.exists():
                shutil.copy(str(lbl_path), str(lbl_dest / lbl_path.name))
                
        print(f"✓ {split_name.capitalize()} set: {len(file_list)} images copied.")

    print("\nDataset split complete!")

if __name__ == "__main__":
    split_dataset()

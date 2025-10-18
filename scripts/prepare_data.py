# scripts/prepare_data.py
import os
import shutil
import random

random.seed(42)

BASE = "data"
RAW = os.path.join(BASE, "raw")
PROCESSED_TRAIN = os.path.join(BASE, "processed", "train")
PROCESSED_VAL = os.path.join(BASE, "processed", "val")

def ensure_dirs():
    os.makedirs(PROCESSED_TRAIN, exist_ok=True)
    os.makedirs(PROCESSED_VAL, exist_ok=True)

def copy_from_pre_split():
    """
    If data/raw has train/ and valid/ (or val/) subfolders, copy them to processed.
    """
    for candidate in ("train", "valid", "val"):
        src = os.path.join(RAW, candidate)
        if os.path.isdir(src):
            print(f"Found pre-split folder: {src}")
            for cls in os.listdir(src):
                cls_src = os.path.join(src, cls)
                if os.path.isdir(cls_src):
                    dst_train = os.path.join(PROCESSED_TRAIN, cls)
                    dst_val = os.path.join(PROCESSED_VAL, cls)  # in this path we may copy from another folder later
                    os.makedirs(dst_train, exist_ok=True)
                    os.makedirs(dst_val, exist_ok=True)
                    # For pre-split we copy files from the candidate folder to corresponding processed folder
                    for f in os.listdir(cls_src):
                        if f.lower().endswith(('.png','.jpg','.jpeg')):
                            shutil.copy(os.path.join(cls_src, f), os.path.join(PROCESSED_TRAIN if candidate == "train" else PROCESSED_VAL, cls, f))
            return True
    return False

def split_raw_direct_classes(train_ratio=0.8):
    """
    If data/raw/<class>/images exist, split 80/20 into processed/train and processed/val
    """
    classes = [d for d in os.listdir(RAW) if os.path.isdir(os.path.join(RAW, d))]
    if not classes:
        return False
    for cls in classes:
        src_dir = os.path.join(RAW, cls)
        imgs = [f for f in os.listdir(src_dir) if f.lower().endswith(('.png','.jpg','.jpeg'))]
        if not imgs:
            continue
        random.shuffle(imgs)
        split_idx = int(len(imgs) * train_ratio)
        train_imgs = imgs[:split_idx]
        val_imgs = imgs[split_idx:]
        dst_train = os.path.join(PROCESSED_TRAIN, cls)
        dst_val = os.path.join(PROCESSED_VAL, cls)
        os.makedirs(dst_train, exist_ok=True)
        os.makedirs(dst_val, exist_ok=True)
        for f in train_imgs:
            shutil.copy(os.path.join(src_dir, f), os.path.join(dst_train, f))
        for f in val_imgs:
            shutil.copy(os.path.join(src_dir, f), os.path.join(dst_val, f))
        print(f"Class {cls}: {len(train_imgs)} -> train, {len(val_imgs)} -> val")
    return True

def main():
    ensure_dirs()
    # Try pre-split copy first (raw/train, raw/valid, raw/val)
    done = copy_from_pre_split()
    if not done:
        print("No pre-split train/valid folders found in data/raw — attempting to split from data/raw/<class> ...")
        ok = split_raw_direct_classes()
        if not ok:
            print("No usable data found in data/raw. Please check that data/raw contains either train/valid subfolders or class folders.")
            return
    print("✅ Data prepared in data/processed/train and data/processed/val")

if __name__ == '__main__':
    main()

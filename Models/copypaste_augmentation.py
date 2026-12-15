import os
import cv2
import random
import numpy as np
from pathlib import Path
from tqdm import tqdm

def load_yolo_labels(label_path):
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                cid = int(parts[0])
                xc, yc, w, h = map(float, parts[1:5])
                boxes.append((cid, xc, yc, w, h))
    return boxes

def save_yolo_labels(label_path, boxes):
    with open(label_path, 'w', encoding='utf-8') as f:
        for b in boxes:
            f.write(f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n")

def augment_rare_classes(dataset_dir, target_classes=[1, 4], num_synthetic_per_target=250):
    """
    Extracts crops of rare classes (Block=1, Pot Hole=4) and augments the dataset
    by pasting them onto random road images to balance the class distribution.
    """
    ds_path = Path(dataset_dir)
    train_img_dir = ds_path / 'images' / 'train'
    train_lbl_dir = ds_path / 'labels' / 'train'
    
    label_files = list(train_lbl_dir.glob('*.txt'))
    print(f"Scanning {len(label_files)} label files for target classes {target_classes}...")
    
    # Collect instances of target classes
    crops_pool = {cid: [] for cid in target_classes}
    all_train_images = list(train_img_dir.glob('*.JPG')) + list(train_img_dir.glob('*.jpg'))
    
    for lf in label_files:
        boxes = load_yolo_labels(lf)
        img_name = lf.stem + '.JPG'
        img_path = train_img_dir / img_name
        if not img_path.exists():
            img_name = lf.stem + '.jpg'
            img_path = train_img_dir / img_name
            if not img_path.exists():
                continue
                
        targets_in_img = [b for b in boxes if b[0] in target_classes]
        if not targets_in_img:
            continue
            
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        H, W = img.shape[:2]
        
        for b in targets_in_img:
            cid, xc, yc, wn, hn = b
            xmin = max(0, int((xc - wn / 2.0) * W))
            ymin = max(0, int((yc - hn / 2.0) * H))
            xmax = min(W, int((xc + wn / 2.0) * W))
            ymax = min(H, int((yc + hn / 2.0) * H))
            
            if (xmax - xmin) > 15 and (ymax - ymin) > 15:
                crop = img[ymin:ymax, xmin:xmax].copy()
                crops_pool[cid].append({
                    'crop': crop,
                    'cid': cid,
                    'aspect': (xmax - xmin) / (ymax - ymin)
                })
                
    for cid in target_classes:
        print(f"Found {len(crops_pool[cid])} source crops for class {cid}")
        
    # Generate synthetic images
    generated_count = 0
    for cid in target_classes:
        pool = crops_pool[cid]
        if not pool:
            continue
        for i in tqdm(range(num_synthetic_per_target), desc=f"Synthesizing Class {cid}"):
            donor = random.choice(pool)
            base_img_path = random.choice(all_train_images)
            base_lbl_path = train_lbl_dir / (base_img_path.stem + '.txt')
            
            base_img = cv2.imread(str(base_img_path))
            if base_img is None:
                continue
            base_H, base_W = base_img.shape[:2]
            existing_boxes = load_yolo_labels(base_lbl_path)
            
            crop = donor['crop']
            cH, cW = crop.shape[:2]
            
            # Random scale jittering (0.6x to 1.4x)
            scale = random.uniform(0.6, 1.4)
            new_W = max(20, min(int(cW * scale), int(base_W * 0.4)))
            new_H = max(20, min(int(cH * scale), int(base_H * 0.4)))
            crop_resized = cv2.resize(crop, (new_W, new_H))
            
            # Random position (lower 70% of the image where road surface exists)
            min_y = int(base_H * 0.25)
            max_y = base_H - new_H - 10
            if max_y <= min_y:
                continue
            pos_x = random.randint(10, base_W - new_W - 10)
            pos_y = random.randint(min_y, max_y)
            
            # Seamless Gaussian edge blend
            mask = np.ones((new_H, new_W), dtype=np.float32)
            mask = cv2.GaussianBlur(mask, (15, 15), 11)
            mask = np.expand_dims(mask, axis=2)
            
            roi = base_img[pos_y:pos_y+new_H, pos_x:pos_x+new_W].astype(np.float32)
            blended = (crop_resized.astype(np.float32) * mask + roi * (1.0 - mask)).astype(np.uint8)
            base_img[pos_y:pos_y+new_H, pos_x:pos_x+new_W] = blended
            
            # Save new synthetic sample
            synth_fn = f"synth_{cid}_{i:04d}.JPG"
            synth_img_path = train_img_dir / synth_fn
            synth_lbl_path = train_lbl_dir / (f"synth_{cid}_{i:04d}.txt")
            
            cv2.imwrite(str(synth_img_path), base_img)
            
            # Add synthetic bbox
            new_xc = (pos_x + new_W / 2.0) / base_W
            new_yc = (pos_y + new_H / 2.0) / base_H
            new_wn = new_W / base_W
            new_hn = new_H / base_H
            
            new_boxes = list(existing_boxes)
            new_boxes.append((cid, new_xc, new_yc, new_wn, new_hn))
            save_yolo_labels(synth_lbl_path, new_boxes)
            generated_count += 1
            
    print(f"\nSuccessfully generated {generated_count} synthetic balanced training samples!")

if __name__ == '__main__':
    ds = r"d:\Real-Time Road Damage Detection and Classification Using Deep Learning\yolo_dataset"
    if os.path.exists(ds):
        augment_rare_classes(ds, target_classes=[1, 4], num_synthetic_per_target=150)
    else:
        print("Dataset directory not found.")


import os
import json
import shutil
from pathlib import Path
from collections import Counter, defaultdict
import random

def create_stratified_yolo_dataset(source_dataset_dir, output_dir, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Creates a stratified YOLO dataset where all 5 classes (especially rare ones like
    Pot Hole with 23 instances and Block with 79 instances) are distributed across
    train, val, and test splits to enable statistically meaningful evaluation on all classes.
    """
    random.seed(seed)
    src_path = Path(source_dataset_dir)
    out_path = Path(output_dir)
    
    classes = ['Alligator', 'Block', 'Longitudinal', 'Transversal', 'Pot Hole']
    
    # 1. Collect all images and their labels from existing yolo_dataset
    # Look into all images and labels folders
    all_img_files = {}
    for split in ['train', 'val', 'test']:
        img_dir = src_path / 'images' / split
        lbl_dir = src_path / 'labels' / split
        if not img_dir.exists():
            continue
        for img_f in list(img_dir.glob('*.JPG')) + list(img_dir.glob('*.jpg')):
            # Ignore synthetic images if any
            if img_f.name.startswith('synth_'):
                continue
            txt_f = lbl_dir / (img_f.stem + '.txt')
            boxes = []
            if txt_f.exists():
                with open(txt_f, 'r', encoding='utf-8') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            boxes.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
            all_img_files[img_f.name] = {
                'img_path': img_f,
                'txt_path': txt_f,
                'boxes': boxes,
                'classes': set(b[0] for b in boxes)
            }
            
    print(f"Total unique original images collected: {len(all_img_files)}")
    
    # 2. Greedy Stratified Partitioning based on rare classes first
    # Order of rarity: Pot Hole (4) -> Block (1) -> Alligator (0) -> Longitudinal (2) -> Transversal (3)
    splits = {'train': [], 'val': [], 'test': []}
    target_proportions = {'train': train_ratio, 'val': val_ratio, 'test': test_ratio}
    
    # Track assigned images
    assigned = set()
    
    # Sort images by rarest class present
    def image_rarity_key(item):
        name, info = item
        cls_set = info['classes']
        if 4 in cls_set: return 0  # Pot Hole
        if 1 in cls_set: return 1  # Block
        if 0 in cls_set: return 2  # Alligator
        if 2 in cls_set: return 3  # Longitudinal
        if 3 in cls_set: return 4  # Transversal
        return 5 # Background
        
    sorted_images = sorted(all_img_files.items(), key=image_rarity_key)
    
    split_class_counts = {
        'train': Counter(),
        'val': Counter(),
        'test': Counter()
    }
    
    for name, info in sorted_images:
        cls_set = info['classes']
        # Find which split needs these classes most
        best_split = None
        best_score = float('inf')
        
        # We want split sizes to roughly match 70/15/15 while balancing rare classes
        for s, ratio in target_proportions.items():
            current_total = len(splits[s])
            expected_total = len(all_img_files) * ratio
            size_penalty = current_total / (expected_total + 1e-5)
            
            # Check class balance penalty
            class_penalty = 0
            for c in cls_set:
                c_current = split_class_counts[s][c]
                # Target class count for this split
                # Estimate total count of class c
                total_c = sum(1 for _, im in all_img_files.items() if c in im['classes'])
                c_expected = total_c * ratio
                class_penalty += c_current / (c_expected + 1e-5)
                
            score = size_penalty * 0.4 + class_penalty * 0.6
            if score < best_score:
                best_score = score
                best_split = s
                
        splits[best_split].append(name)
        assigned.add(name)
        for b in info['boxes']:
            split_class_counts[best_split][b[0]] += 1
            
    # 3. Write out new stratified dataset
    for s in ['train', 'val', 'test']:
        (out_path / 'images' / s).mkdir(parents=True, exist_ok=True)
        (out_path / 'labels' / s).mkdir(parents=True, exist_ok=True)
        
        for name in splits[s]:
            info = all_img_files[name]
            dst_img = out_path / 'images' / s / name
            dst_txt = out_path / 'labels' / s / (Path(name).stem + '.txt')
            
            if not dst_img.exists():
                shutil.copy2(info['img_path'], dst_img)
            if info['txt_path'].exists() and not dst_txt.exists():
                shutil.copy2(info['txt_path'], dst_txt)
                
    # 4. Generate data.yaml
    yaml_content = f"""# Stratified Road Damage Detection Dataset (DRDD 2025)
# This split balances rare classes (Pot Hole & Block) across all splits
path: {str(out_path.resolve()).replace('\\\\', '/')}
train: images/train
val: images/val
test: images/test

names:
  0: Alligator
  1: Block
  2: Longitudinal
  3: Transversal
  4: Pot Hole
"""
    with open(out_path / 'data.yaml', 'w', encoding='utf-8') as f:
        f.write(yaml_content)
        
    print("\n" + "="*60)
    print("STRATIFIED DATASET CREATION SUMMARY")
    print("="*60)
    for s in ['train', 'val', 'test']:
        print(f"\nSplit '{s}': {len(splits[s])} images")
        for cid in range(5):
            print(f"  - {classes[cid]}: {split_class_counts[s][cid]} annotations")
    print(f"\nStratified dataset created at: {out_path}")
    print(f"Config saved at: {out_path / 'data.yaml'}")
    print("="*60)

if __name__ == '__main__':
    src = r"d:\Real-Time Road Damage Detection and Classification Using Deep Learning\yolo_dataset"
    out = r"d:\Real-Time Road Damage Detection and Classification Using Deep Learning\yolo_dataset_stratified"
    if os.path.exists(src):
        create_stratified_yolo_dataset(src, out)
    else:
        print("Source dataset not found.")


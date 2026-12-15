import os
import json
import shutil
from pathlib import Path
from collections import Counter
from tqdm import tqdm

def convert_coco_to_yolo(base_dir, output_dir, copy_images=True):
    base_path = Path(base_dir)
    out_path = Path(output_dir)
    
    img_src_dir = base_path / 'Images'
    if not img_src_dir.exists():
        raise FileNotFoundError(f"Source images directory not found at {img_src_dir}")
        
    splits = {
        'train': 'voc07_train.json',
        'val': 'voc07_trainval.json',
        'test': 'voc07_test.json'
    }
    
    classes = ['Alligator', 'Block', 'Longitudinal', 'Transversal', 'Pot Hole']
    
    # Create directories
    for split in splits.keys():
        (out_path / 'images' / split).mkdir(parents=True, exist_ok=True)
        (out_path / 'labels' / split).mkdir(parents=True, exist_ok=True)
        
    print(f"Converting datasets from: {base_path}")
    print(f"Output directory: {out_path}")
    
    stats = {}
    
    for split, json_file in splits.items():
        json_path = base_path / json_file
        if not json_path.exists():
            print(f"Warning: {json_path} does not exist, skipping split '{split}'")
            continue
            
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        images_info = {img['id']: img for img in data['images']}
        
        # Group annotations by image_id
        img_annotations = {}
        for ann in data['annotations']:
            iid = ann['image_id']
            if iid not in img_annotations:
                img_annotations[iid] = []
            img_annotations[iid].append(ann)
            
        class_counter = Counter()
        images_processed = 0
        boxes_written = 0
        
        print(f"\nProcessing split: {split} ({len(images_info)} images)...")
        for iid, img_info in tqdm(images_info.items(), desc=split):
            fn = img_info['file_name']
            src_img = img_src_dir / fn
            
            if not src_img.exists():
                print(f"Warning: image file {src_img} not found, skipping.")
                continue
                
            dst_img = out_path / 'images' / split / fn
            if copy_images and not dst_img.exists():
                shutil.copy2(src_img, dst_img)
            elif not copy_images and not dst_img.exists():
                # On Windows/Linux symlink or copy
                try:
                    os.link(src_img, dst_img)
                except Exception:
                    shutil.copy2(src_img, dst_img)
                    
            # Generate label text file
            txt_fn = os.path.splitext(fn)[0] + '.txt'
            dst_txt = out_path / 'labels' / split / txt_fn
            
            W = float(img_info['width'])
            H = float(img_info['height'])
            
            anns = img_annotations.get(iid, [])
            yolo_lines = []
            for ann in anns:
                cid = ann['category_id']
                x, y, w, h = ann['bbox']
                
                # Convert to YOLO center format normalized [0, 1]
                xc = (x + w / 2.0) / W
                yc = (y + h / 2.0) / H
                wn = w / W
                hn = h / H
                
                # Clip to valid range [0, 1]
                xc = max(0.0, min(1.0, xc))
                yc = max(0.0, min(1.0, yc))
                wn = max(0.0, min(1.0, wn))
                hn = max(0.0, min(1.0, hn))
                
                if wn > 0.0001 and hn > 0.0001:
                    yolo_lines.append(f"{cid} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
                    class_counter[cid] += 1
                    boxes_written += 1
                    
            with open(dst_txt, 'w', encoding='utf-8') as lf:
                lf.write('\n'.join(yolo_lines) + ('\n' if yolo_lines else ''))
                
            images_processed += 1
            
        stats[split] = {
            'images': images_processed,
            'boxes': boxes_written,
            'class_dist': {classes[cid]: class_counter[cid] for cid in range(len(classes))}
        }
        
    # Write data.yaml
    yaml_content = f"""# Road Damage Detection & Classification Dataset (DRDD 2025)
path: ./yolo_dataset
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
    yaml_path = out_path / 'data.yaml'
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
        
    print("\n" + "="*50)
    print("CONVERSION SUMMARY:")
    for split, s in stats.items():
        print(f"\nSplit '{split}': {s['images']} images, {s['boxes']} annotations")
        for cls_name, cnt in s['class_dist'].items():
            print(f"  - {cls_name}: {cnt}")
    print(f"\nCreated data.yaml at: {yaml_path}")
    print("="*50)

if __name__ == '__main__':
    base_dir = r"d:\Real-Time Road Damage Detection and Classification Using Deep Learning\RoadDamageDataset2025"
    output_dir = r"d:\Real-Time Road Damage Detection and Classification Using Deep Learning\yolo_dataset"
    convert_coco_to_yolo(base_dir, output_dir, copy_images=True)


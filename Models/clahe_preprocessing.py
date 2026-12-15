import cv2
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm

def apply_clahe_to_image(image_bgr, clip_limit=2.0, tile_grid_size=(8, 8)):
    """
    Applies Contrast Limited Adaptive Histogram Equalization (CLAHE)
    to the Luminance channel in LAB color space to equalize asphalt contrast
    and reduce harsh shadow artifacts without distorting color information.
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_clahe = clahe.apply(l)
    lab_clahe = cv2.merge((l_clahe, a, b))
    result_bgr = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
    return result_bgr

def process_directory(input_dir, output_dir, clip_limit=2.0, tile_grid_size=(8, 8)):
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG')
    image_files = [f for f in in_path.iterdir() if f.suffix in image_extensions]
    
    print(f"Applying CLAHE shadow normalization to {len(image_files)} images...")
    for img_file in tqdm(image_files, desc="CLAHE Filtering"):
        img = cv2.imread(str(img_file))
        if img is None:
            continue
        enhanced = apply_clahe_to_image(img, clip_limit, tile_grid_size)
        dst_file = out_path / img_file.name
        cv2.imwrite(str(dst_file), enhanced)
    print(f"Finished! Enhanced images saved to {out_path}")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Apply CLAHE illumination normalization to road damage images")
    parser.add_argument('--input', type=str, default=r"d:\Real-Time Road Damage Detection and Classification Using Deep Learning\yolo_dataset\images\val")
    parser.add_argument('--output', type=str, default=r"d:\Real-Time Road Damage Detection and Classification Using Deep Learning\yolo_dataset\images\val_clahe")
    parser.add_argument('--clip_limit', type=float, default=2.0)
    args = parser.parse_args()
    
    if os.path.exists(args.input):
        process_directory(args.input, args.output, args.clip_limit)
    else:
        print(f"Input directory does not exist: {args.input}")


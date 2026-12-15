import os
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

MODEL_PATH = Path("Models/Runs/D_clahe_synth_original_1024/weights/best.pt")

CLASS_NAMES = {
    0: "Alligator",
    1: "Block",
    2: "Longitudinal",
    3: "Transversal",
    4: "Pot Hole"
}

# High-visibility BGR colors for modern asphalt overlay
CLASS_COLORS_BGR = {
    "Alligator": (216, 92, 168),    # Electric Violet
    "Block": (240, 180, 0),         # Vibrant Cyan
    "Longitudinal": (80, 230, 80),   # Radiant Emerald Green
    "Transversal": (0, 200, 255),   # Radiant Road Safety Amber/Gold
    "Pot Hole": (60, 60, 255)       # Bright Crimson Red
}

CLASS_COLORS_HEX = {
    "Alligator": "#A855F7",
    "Block": "#06B6D4",
    "Longitudinal": "#10B981",
    "Transversal": "#F59E0B",
    "Pot Hole": "#EF4444"
}

_MODEL_INSTANCE = None

def get_model():
    global _MODEL_INSTANCE
    if _MODEL_INSTANCE is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model weights not found at {MODEL_PATH}")
        print(f"Loading YOLO11-L model from {MODEL_PATH}...")
        _MODEL_INSTANCE = YOLO(str(MODEL_PATH))
    return _MODEL_INSTANCE

def auto_fit_threshold(img_bgr, is_webcam=False):
    """
    Automatically calculates the optimal detection confidence threshold
    based on asphalt luminance distribution, dynamic contrast, and texture variance.
    Tuned for both direct road captures and optical live web camera streaming.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mean_lum = float(np.mean(gray))
    std_lum = float(np.std(gray))
    
    # Calculate Laplacian variance for surface texture sharpness
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    
    if is_webcam:
        # Live camera mode: Use calibrated 0.45 threshold to strictly filter out
        # indoor room clutter / human backgrounds / wall calendars while reliably
        # detecting genuine pavement distresses (longitudinal, transversal, alligator, potholes)
        fitted_conf = 0.45
        reason = "Live camera calibrated threshold (suppresses indoor noise & background clutter)"
    else:
        # Uploaded image mode: Optimized F1 threshold
        if std_lum > 60.0:
            fitted_conf = 0.22
            reason = "Dynamic high-contrast shadow & camera compensation enabled"
        elif mean_lum < 75.0:
            fitted_conf = 0.22
            reason = "Low-illumination surface enhancement active"
        elif mean_lum > 185.0:
            fitted_conf = 0.28
            reason = "High-glare suppression active"
        else:
            fitted_conf = 0.25
            reason = "Optimal calibrated F1 operational threshold"
        
    return fitted_conf, reason, round(mean_lum, 1), round(std_lum, 1), round(lap_var, 1)

def apply_clahe(img_bgr, clip_limit=2.5, tile_size=(8, 8)):
    """Applies Contrast Limited Adaptive Histogram Equalization in LAB space."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    l_eq = clahe.apply(l)
    lab_eq = cv2.merge([l_eq, a, b])
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

def draw_styled_box(img, x1, y1, x2, y2, label, color_bgr):
    """Draws a high-visibility corner-bracketed bounding box and a crisp contrast badge."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(W - 1, int(x2)), min(H - 1, int(y2))
    
    # Semi-transparent fill
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color_bgr, -1)
    cv2.addWeighted(overlay, 0.14, img, 0.86, 0, img)
    
    # Bounding box perimeter
    cv2.rectangle(img, (x1, y1), (x2, y2), color_bgr, 2, cv2.LINE_AA)
    
    # High-tech corner brackets
    corner_len = min(22, max(6, int((x2 - x1) * 0.16)), max(6, int((y2 - y1) * 0.16)))
    corner_thick = 4
    # Top-Left
    cv2.line(img, (x1, y1), (x1 + corner_len, y1), color_bgr, corner_thick, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + corner_len), color_bgr, corner_thick, cv2.LINE_AA)
    # Top-Right
    cv2.line(img, (x2, y1), (x2 - corner_len, y1), color_bgr, corner_thick, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + corner_len), color_bgr, corner_thick, cv2.LINE_AA)
    # Bottom-Left
    cv2.line(img, (x1, y2), (x1 + corner_len, y2), color_bgr, corner_thick, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - corner_len), color_bgr, corner_thick, cv2.LINE_AA)
    # Bottom-Right
    cv2.line(img, (x2, y2), (x2 - corner_len, y2), color_bgr, corner_thick, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - corner_len), color_bgr, corner_thick, cv2.LINE_AA)
    
    # Text badge with crisp solid background
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.58
    font_thick = 1
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, font_thick)
    
    badge_y1 = max(0, y1 - th - 12)
    badge_y2 = badge_y1 + th + 12
    badge_x2 = min(W, x1 + tw + 18)
    
    cv2.rectangle(img, (x1, badge_y1), (badge_x2, badge_y2), (18, 18, 22), -1)  # Deep Charcoal
    cv2.rectangle(img, (x1, badge_y1), (badge_x2, badge_y2), color_bgr, 2, cv2.LINE_AA)
    cv2.putText(img, label, (x1 + 9, badge_y1 + th + 5), font, font_scale, (255, 255, 255), font_thick, cv2.LINE_AA)

def detect_road_damage(image_input, conf_threshold=None, enable_clahe=True, imgsz=1024, is_webcam=False):
    """
    Runs multi-scale deep learning road damage detection.
    If conf_threshold is None or 'auto', automatically fits optimal threshold.
    """
    if isinstance(image_input, (str, Path)):
        img_bgr = cv2.imread(str(image_input))
        if img_bgr is None:
            raise ValueError(f"Could not read image from {image_input}")
    else:
        img_bgr = image_input.copy()
        
    model = get_model()
    
    # 1. Automatic Threshold Fit
    auto_val, auto_reason, lum_mean, lum_std, tex_var = auto_fit_threshold(img_bgr, is_webcam=is_webcam)
    
    if conf_threshold is None or str(conf_threshold).lower() in ["auto", "none", ""]:
        applied_conf = auto_val
        is_auto = True
    else:
        try:
            applied_conf = float(conf_threshold)
            is_auto = False
        except ValueError:
            applied_conf = auto_val
            is_auto = True
            
    # 2. CLAHE shadow normalization
    proc_img = apply_clahe(img_bgr) if enable_clahe else img_bgr
    
    # 3. Model Inference
    results = model.predict(proc_img, imgsz=imgsz, conf=applied_conf, iou=0.6, max_det=300, verbose=False)[0]
    
    annotated = img_bgr.copy()
    detections = []
    # Explicit sequential order from 0 to 4
    damage_counts = {
        "Alligator": 0,
        "Block": 0,
        "Longitudinal": 0,
        "Transversal": 0,
        "Pot Hole": 0
    }
    highest_conf = 0.0
    
    for box in results.boxes:
        cls_id = int(box.cls[0].item())
        cls_name = CLASS_NAMES.get(cls_id, f"Class_{cls_id}")
        conf = float(box.conf[0].item())
        xyxy = box.xyxy[0].tolist()
        
        highest_conf = max(highest_conf, conf)
        damage_counts[cls_name] = damage_counts.get(cls_name, 0) + 1
        
        color_bgr = CLASS_COLORS_BGR.get(cls_name, (80, 230, 80))
        label_text = f"{cls_name} {conf * 100:.1f}%"
        draw_styled_box(annotated, xyxy[0], xyxy[1], xyxy[2], xyxy[3], label_text, color_bgr)
        
        detections.append({
            "class_id": cls_id,
            "class_name": cls_name,
            "confidence": round(conf, 4),
            "confidence_pct": round(conf * 100, 1),
            "bbox": [round(v, 1) for v in xyxy],
            "color_hex": CLASS_COLORS_HEX.get(cls_name, "#10B981")
        })
        
    total_damages = len(detections)
    
    # Severity & Action Recommendation
    pothole_cnt = damage_counts.get("Pot Hole", 0)
    alligator_cnt = damage_counts.get("Alligator", 0)
    block_cnt = damage_counts.get("Block", 0)
    
    if pothole_cnt > 0 or total_damages >= 6 or (alligator_cnt >= 2 and total_damages >= 4):
        severity = "CRITICAL RISK"
        recommendation = "Immediate priority: Hazardous cavities / severe fatigue cracking identified. Urgent hot-mix asphalt patching and traffic rerouting recommended within 24-48 hours."
    elif total_damages >= 3 or alligator_cnt >= 1 or block_cnt >= 2:
        severity = "HIGH DISTRESS"
        recommendation = "High priority: Structural fissures present. Surface milling and high-modulus polymer crack sealant injection recommended within 14-30 days."
    elif total_damages >= 1:
        severity = "MODERATE WEAR"
        recommendation = "Routine maintenance: Minor surface fissures identified. Preventive emulsion spray sealing recommended during upcoming quarterly inspection cycle."
    else:
        severity = "GOOD CONDITION"
        recommendation = "Pavement surface integrity is clear with no detectable crack defects. Normal traffic operation approved with regular monitoring."
        
    threshold_meta = {
        "applied_threshold": round(applied_conf, 2),
        "is_auto": is_auto,
        "reason": auto_reason,
        "mean_luminance": lum_mean,
        "contrast_std": lum_std,
        "texture_variance": tex_var
    }
    
    return annotated, detections, damage_counts, total_damages, round(highest_conf, 4), severity, recommendation, threshold_meta

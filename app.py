import os
import json
import uuid
import base64
from functools import wraps
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
from flask import (
    Flask, render_template, request, redirect, url_for,
    flash, session, jsonify, send_file
)
from werkzeug.utils import secure_filename

import database
import detector
import report_generator

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "road_damage_carbon_secret_2026_super_secure")

UPLOAD_FOLDER = Path("static/uploads")
REPORT_FOLDER = Path("static/reports")
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# ----------------- Authentication Decorator -----------------
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "user_id" not in session:
            flash("Please sign in to access this feature.", "warning")
            return redirect(url_for("login", next=request.url))
        return f(*args, **kwargs)
    return decorated_function

# ----------------- Context Processor -----------------
@app.context_processor
def inject_global_data():
    return {
        "project_title": "Real-Time Road Damage Detection and Classification Using Deep Learning",
        "current_user": session.get("username"),
        "logged_in": "user_id" in session,
        "overall_map50": 72.2,
        "overall_map": 47.7,
        "recall_pct": 72.9,
        "precision_pct": 51.4,
        "fps_t4": 10.3,
        "model_architecture": "YOLO11-L Enhanced (CLAHE + Gaussian-Feathered Synthesis)"
    }

# ----------------- Routes -----------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if "user_id" in session:
        return redirect(url_for("upload_image"))
        
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")
        
        if not username or not email or not password:
            flash("All fields are required.", "danger")
            return render_template("register.html")
            
        if len(password) < 6:
            flash("Password must be at least 6 characters.", "danger")
            return render_template("register.html")
            
        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return render_template("register.html")
            
        success, user_id, message = database.register_user(username, email, password)
        if success:
            flash("Registration successful! You may now sign in with your credentials.", "success")
            return redirect(url_for("login"))
        else:
            flash(message, "danger")
            return render_template("register.html")
            
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("upload_image"))
        
    if request.method == "POST":
        ident = request.form.get("username_or_email", "").strip()
        password = request.form.get("password", "")
        
        if not ident or not password:
            flash("Please enter both username/email and password.", "danger")
            return render_template("login.html")
            
        success, user = database.authenticate_user(ident, password)
        if success:
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["email"] = user["email"]
            flash(f"Welcome back, {user['username']}! Authentication successful.", "success")
            next_page = request.args.get("next")
            return redirect(next_page if next_page else url_for("upload_image"))
        else:
            flash("Invalid username/email or password.", "danger")
            return render_template("login.html")
            
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    flash("You have been signed out safely.", "info")
    return redirect(url_for("index"))

# Prediction routes: two separate pages as requested
@app.route("/prediction")
@login_required
def prediction():
    return redirect(url_for("upload_image"))

@app.route("/upload-image")
@login_required
def upload_image():
    samples = []
    samples_dir = Path("static/samples")
    if samples_dir.exists():
        for p in samples_dir.iterdir():
            if p.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                samples.append({
                    "name": p.name,
                    "url": f"/static/samples/{p.name}"
                })
    return render_template("upload_image.html", samples=samples)

@app.route("/live-camera")
@login_required
def live_camera():
    return render_template("live_camera.html")

@app.route("/api/predict", methods=["POST"])
@login_required
def api_predict():
    use_clahe = request.form.get("use_clahe", "true").lower() == "true"
    conf_thresh = request.form.get("conf_threshold", "auto")
    sample_name = request.form.get("sample_image")
    file = request.files.get("image_file")
    
    unique_id = uuid.uuid4().hex[:10]
    
    if sample_name:
        sample_filename = secure_filename(sample_name)
        sample_path = Path("static/samples") / sample_filename
        if not sample_path.exists():
            for p in Path("static/samples").iterdir():
                if p.name.lower() == sample_filename.lower():
                    sample_path = p
                    break
        if not sample_path.exists():
            return jsonify({"success": False, "error": "Sample image not found"}), 404
        orig_filename = sample_path.name
        img_bgr = cv2.imread(str(sample_path))
    elif file and file.filename:
        if not allowed_file(file.filename):
            return jsonify({"success": False, "error": "Invalid image format. Supported: JPG, PNG, WEBP"}), 400
        orig_filename = secure_filename(file.filename)
        in_memory = file.read()
        nparr = np.frombuffer(in_memory, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    else:
        return jsonify({"success": False, "error": "No image uploaded or sample selected"}), 400
        
    if img_bgr is None:
        return jsonify({"success": False, "error": "Failed to decode image data"}), 400
        
    # Save input image
    in_save_name = f"in_{unique_id}_{orig_filename}"
    in_save_path = UPLOAD_FOLDER / in_save_name
    cv2.imwrite(str(in_save_path), img_bgr)
    
    # Run model detection with auto-fit threshold
    annotated_bgr, detections, damage_counts, total_damages, highest_conf, severity, recommendation, tmeta = detector.detect_road_damage(
        img_bgr, conf_threshold=conf_thresh, enable_clahe=use_clahe
    )
    
    # Save output annotated image
    out_save_name = f"out_{unique_id}_{orig_filename}"
    out_save_path = UPLOAD_FOLDER / out_save_name
    cv2.imwrite(str(out_save_path), annotated_bgr)
    
    # Save inspection record to SQLite
    ins_id = database.save_inspection(
        user_id=session["user_id"],
        filename=orig_filename,
        input_image=str(in_save_path).replace("\\", "/"),
        output_image=str(out_save_path).replace("\\", "/"),
        damage_counts=json.dumps(damage_counts),
        total_damages=total_damages,
        severity=severity,
        highest_conf=highest_conf,
        recommendation=recommendation,
        detections_json=json.dumps(detections)
    )
    
    return jsonify({
        "success": True,
        "inspection_id": ins_id,
        "result_url": f"/result/{ins_id}",
        "input_url": f"/static/uploads/{in_save_name}",
        "output_url": f"/static/uploads/{out_save_name}",
        "total_damages": total_damages,
        "damage_counts": damage_counts,
        "detections": detections,
        "highest_conf": highest_conf,
        "highest_conf_pct": round(highest_conf * 100, 1),
        "severity": severity,
        "recommendation": recommendation,
        "threshold_meta": tmeta,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })

@app.route("/api/predict-webcam", methods=["POST"])
@login_required
def api_predict_webcam():
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"success": False, "error": "Missing frame data"}), 400
        
    img_data = data["image"]
    if "," in img_data:
        img_data = img_data.split(",")[1]
        
    try:
        raw_bytes = base64.b64decode(img_data)
        nparr = np.frombuffer(raw_bytes, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("Decoded image is empty")
    except Exception as e:
        return jsonify({"success": False, "error": f"Image decoding error: {e}"}), 400
        
    conf_thresh = data.get("conf_threshold", "auto")
    use_clahe = bool(data.get("use_clahe", True))
    
    # Fast in-memory inference at 640px, calibrated for live camera
    # Live streaming frames are processed in-memory to eliminate disk bloat and ensure sub-second response
    _, detections, damage_counts, total_damages, highest_conf, severity, recommendation, tmeta = detector.detect_road_damage(
        img_bgr, conf_threshold=conf_thresh, enable_clahe=use_clahe, imgsz=640, is_webcam=True
    )
    
    return jsonify({
        "success": True,
        "total_damages": total_damages,
        "damage_counts": damage_counts,
        "detections": detections,
        "highest_conf": highest_conf,
        "highest_conf_pct": round(highest_conf * 100, 1),
        "severity": severity,
        "recommendation": recommendation,
        "threshold_meta": tmeta
    })

@app.route("/result/<int:inspection_id>")
@login_required
def result(inspection_id):
    ins = database.get_inspection(inspection_id, user_id=session["user_id"])
    if not ins:
        flash("Inspection record not found or access denied.", "danger")
        return redirect(url_for("upload_image"))
        
    try:
        damage_counts = json.loads(ins["damage_counts"])
    except Exception:
        damage_counts = {}
        
    try:
        detections = json.loads(ins["detections_json"])
    except Exception:
        detections = []
        
    return render_template(
        "result.html",
        inspection=ins,
        damage_counts=damage_counts,
        detections=detections
    )

@app.route("/download-report/<int:inspection_id>")
@login_required
def download_report(inspection_id):
    ins = database.get_inspection(inspection_id, user_id=session["user_id"])
    if not ins:
        flash("Inspection record not found or access denied.", "danger")
        return redirect(url_for("upload_image"))
        
    pdf_path = REPORT_FOLDER / f"Road_Damage_Report_{inspection_id}.pdf"
    report_generator.generate_pdf_report(ins, str(pdf_path))
    
    return send_file(
        str(pdf_path),
        as_attachment=True,
        download_name=f"Road_Damage_Inspection_Audit_{inspection_id}.pdf",
        mimetype="application/pdf"
    )

@app.route("/performance")
@login_required
def performance():
    metrics_path = Path("Models/Runs/results/D_clahe_synth_original_1024.json")
    results_data = {}
    if metrics_path.exists():
        with open(metrics_path) as f:
            results_data = json.load(f)
            
    return render_template("performance.html", results=results_data)

@app.route("/charts")
@login_required
def charts():
    return render_template("charts.html")

if __name__ == "__main__":
    database.init_db()
    print("Starting Road Damage Detection Web Server on http://127.0.0.1:5000 ...")
    # use_reloader=False prevents Windows Python 3.13 socket tear-down WinError 10038 during file edits
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)

import json
from app import app

client = app.test_client()

print("1. Testing GET / (Home page)...")
res = client.get("/")
assert res.status_code == 200
assert b"Real-Time Road Damage Detection" in res.data
print("   -> OK (Status 200)")

print("2. Testing GET /login ...")
res = client.get("/login")
assert res.status_code == 200
assert b"Inspector Access" in res.data
print("   -> OK (Status 200)")

print("3. Testing GET /register ...")
res = client.get("/register")
assert res.status_code == 200
assert b"Create Account" in res.data
print("   -> OK (Status 200)")

print("4. Testing Protected route redirect when not logged in (/upload-image)...")
res = client.get("/upload-image", follow_redirects=False)
assert res.status_code in [302, 301]
assert "/login" in res.headers["Location"]
print("   -> OK (Redirected to /login)")

print("5. Testing Authentication POST /login with demo_inspector...")
res = client.post("/login", data={
    "username_or_email": "demo_inspector",
    "password": "admin123"
}, follow_redirects=True)
assert res.status_code == 200
assert b"Welcome back, demo_inspector" in res.data
print("   -> OK (Authenticated successfully)")

print("6. Testing GET /upload-image (dedicated Upload page)...")
res = client.get("/upload-image")
assert res.status_code == 200
assert b"Upload Road Image for AI Inspection" in res.data
print("   -> OK (Upload Image page rendered)")

print("7. Testing GET /live-camera (dedicated Live Camera page)...")
res = client.get("/live-camera")
assert res.status_code == 200
assert b"Live Web Camera Road Damage Scanner" in res.data
print("   -> OK (Live Camera page rendered)")

print("8. Testing GET /performance (Dynamic Graphics Architecture)...")
res = client.get("/performance")
assert res.status_code == 200
assert b"End-to-End Pavement Inspection Neural Pipeline" in res.data
assert b"dynamicPerformanceChart" in res.data
assert b"dynamicPrCurveChart" in res.data
assert b"datasetMatrixGraph" in res.data
assert b"confusionMatrixTable" in res.data
print("   -> OK (Dynamic Graphics Performance page rendered with dynamic heatmap and PR curve)")

print("9. Testing GET /charts (Modern 3D Pie Charts)...")
res = client.get("/charts")
assert res.status_code == 200
assert b"classAccuracyPieChart" in res.data
assert b"trainingDataBreakdownPieChart" in res.data
print("   -> OK (Charts page rendered with both modern pie charts)")

print("10. Testing POST /api/predict with Auto-Fit Threshold...")
res = client.post("/api/predict", data={
    "sample_image": "1374.JPG",
    "conf_threshold": "auto",
    "use_clahe": "true"
})
if res.status_code != 200:
    print(f"Error {res.status_code}: {res.data.decode('utf-8')}")
assert res.status_code == 200
data = json.loads(res.data.decode("utf-8"))
assert data["success"] is True
assert "result_url" in data
assert "threshold_meta" in data
ins_id = data["inspection_id"]
print(f"   -> OK (Detection succeeded! Inspection ID: {ins_id}, Result URL: {data['result_url']})")

print(f"11. Testing GET /result/{ins_id} (Dedicated Result Page)...")
res = client.get(f"/result/{ins_id}")
assert res.status_code == 200
assert b"Inspection Findings & Distress Diagnostics" in res.data
assert b"Original Pavement Surface" in res.data
assert b"AI Detection Overlay" in res.data
assert b"Download PDF Report" in res.data  # Verify PDF downloader is present on result page
print("   -> OK (Dedicated Result Page rendered successfully with PDF download option)")

print(f"12. Testing GET /download-report/{ins_id} (PDF Generation & Download)...")
res = client.get(f"/download-report/{ins_id}")
assert res.status_code == 200
assert res.headers["Content-Type"] == "application/pdf"
assert len(res.data) > 1000
print(f"   -> OK (PDF Report successfully generated and downloaded! Size: {len(res.data)} bytes)")

print("13. Testing POST /api/predict-webcam (In-Memory, No Disk Files Written)...")
import cv2
import numpy as np
import base64
from pathlib import Path

# Count files before
upload_dir = Path("static/uploads")
files_before = len(list(upload_dir.glob("cam_*")))

# Create synthetic 480x640 frame
test_frame = np.full((480, 640, 3), 115, dtype=np.uint8)
cv2.line(test_frame, (120, 200), (500, 250), (35, 35, 35), 4)
_, buf = cv2.imencode(".jpg", test_frame)
b64_frame = "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")

res = client.post("/api/predict-webcam", json={
    "image": b64_frame,
    "conf_threshold": "auto",
    "use_clahe": True
})
assert res.status_code == 200
wdata = json.loads(res.data.decode("utf-8"))
assert wdata["success"] is True
assert "detections" in wdata
assert "damage_counts" in wdata
assert "threshold_meta" in wdata
assert wdata["threshold_meta"]["applied_threshold"] == 0.45  # Live camera calibrated threshold

# Ensure NO files were created on disk
files_after = len(list(upload_dir.glob("cam_*")))
assert files_before == files_after == 0, f"Error: cam files created on disk! before={files_before}, after={files_after}"
print(f"   -> OK (In-memory live inference succeeded! Threshold: {wdata['threshold_meta']['applied_threshold']}, Cam files on disk: 0)")

print("\n========================================================")
print("ALL 13 UNIT TESTS PASSED! FULL SYSTEM VERIFIED & COMPLIANT")
print("========================================================")
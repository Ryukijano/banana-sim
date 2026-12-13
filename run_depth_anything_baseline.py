#!/usr/bin/env python3
"""Phase 1 specialist baseline: Depth-Anything-V2-Metric-Indoor-Small on BananaSim fixture."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

BASE = Path("/home/aimsgroupuol/AIMSgeneral/Gyanateet/banana_sim")
FIXTURE = BASE / "fixture"
OUT = BASE / "predicted_da2"
OUT.mkdir(parents=True, exist_ok=True)

shutil.copy2(FIXTURE / "rgb.png", OUT / "rgb.png")
shutil.copy2(FIXTURE / "camera.json", OUT / "camera.json")
shutil.copy2(FIXTURE / "labels.npy", OUT / "labels.npy")
shutil.copy2(FIXTURE / "normals.npy", OUT / "normals.npy")

model_id = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[da2] Loading {model_id} on {device}...")
processor = AutoImageProcessor.from_pretrained(model_id)
model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()

img = Image.open(FIXTURE / "rgb.png").convert("RGB")
W, H = img.size
inputs = processor(images=img, return_tensors="pt").to(device)
with torch.no_grad():
    pred = model(**inputs).predicted_depth

depth_pred = torch.nn.functional.interpolate(
    pred.unsqueeze(1), size=(H, W), mode="bicubic", align_corners=False
).squeeze().cpu().numpy().astype(np.float32)

np.save(OUT / "depth_m.npy", depth_pred)

gt = np.load(FIXTURE / "depth_m.npy").astype(np.float64)
labels = np.load(FIXTURE / "labels.npy")
valid = (gt > 0.05) & (labels > 0) & np.isfinite(depth_pred) & (depth_pred > 0.05)
d_p = depth_pred[valid].astype(np.float64)
d_g = gt[valid]

# Raw metric error and median-scale-aligned error
abs_rel = float(np.mean(np.abs(d_p - d_g) / d_g))
rmse_m = float(np.sqrt(np.mean((d_p - d_g) ** 2)))
d1 = float(np.mean(np.maximum(d_p / d_g, d_g / d_p) < 1.25))

scale_med = float(np.median(d_g) / np.median(d_p))
d_p_aligned = d_p * scale_med
abs_rel_aligned = float(np.mean(np.abs(d_p_aligned - d_g) / d_g))
rmse_aligned_m = float(np.sqrt(np.mean((d_p_aligned - d_g) ** 2)))

# Also save scale-aligned depth for controlled geometry test
OUT_ALIGNED = BASE / "predicted_da2_scaled"
OUT_ALIGNED.mkdir(parents=True, exist_ok=True)
for fn in ("rgb.png", "camera.json", "labels.npy", "normals.npy"):
    shutil.copy2(FIXTURE / fn, OUT_ALIGNED / fn)
np.save(OUT_ALIGNED / "depth_m.npy", (depth_pred * scale_med).astype(np.float32))

metrics = {
    "model_id": model_id,
    "valid_px": int(np.sum(valid)),
    "raw_abs_rel": round(abs_rel, 4),
    "raw_rmse_m": round(rmse_m, 4),
    "raw_delta_1_25": round(d1, 4),
    "median_scale_factor": round(scale_med, 4),
    "scale_aligned_abs_rel": round(abs_rel_aligned, 4),
    "scale_aligned_rmse_m": round(rmse_aligned_m, 4),
}
(OUT / "depth_metrics.json").write_text(json.dumps(metrics, indent=2))
print("[da2] Metrics:", json.dumps(metrics, indent=2))

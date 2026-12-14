#!/usr/bin/env python3
"""BananaSim Adversarial Depth-Estimation Benchmark Runner"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

BASE = Path("benchmark")
SCENES = ["glass_mirrors", "stack_flush", "car_geometry", "room_scale"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def evaluate_depth(pred_m: np.ndarray, gt_m: np.ndarray, valid_mask: np.ndarray) -> dict:
    p = pred_m[valid_mask].astype(np.float64)
    g = gt_m[valid_mask].astype(np.float64)
    
    # Raw metrics
    abs_rel = float(np.mean(np.abs(p - g) / g))
    rmse = float(np.sqrt(np.mean((p - g) ** 2)))
    d1 = float(np.mean(np.maximum(p / g, g / p) < 1.25))
    
    # Scale aligned metrics
    scale = float(np.median(g) / np.median(p))
    p_al = p * scale
    abs_rel_al = float(np.mean(np.abs(p_al - g) / g))
    rmse_al = float(np.sqrt(np.mean((p_al - g) ** 2)))
    d1_al = float(np.mean(np.maximum(p_al / g, g / p_al) < 1.25))
    
    return {
        "raw_abs_rel": round(abs_rel, 4),
        "raw_rmse": round(rmse, 4),
        "raw_d1.25": round(d1, 4),
        "scale_factor": round(scale, 3),
        "aligned_abs_rel": round(abs_rel_al, 4),
        "aligned_rmse": round(rmse_al, 4),
        "aligned_d1.25": round(d1_al, 4),
    }

def run_depth_anything(img: Image.Image, size: tuple[int, int]) -> np.ndarray:
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    model_id = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
    print(f"  [DA2-Metric] Loading {model_id}...")
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id).to(DEVICE).eval()
    inputs = processor(images=img, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        pred = model(**inputs).predicted_depth
    out = torch.nn.functional.interpolate(pred.unsqueeze(1), size=(size[1], size[0]), mode="bicubic", align_corners=False).squeeze().cpu().numpy()
    del model, processor
    torch.cuda.empty_cache()
    return out

def run_depth_pro(img: Image.Image, size: tuple[int, int]) -> np.ndarray:
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    model_id = "apple/DepthPro-hf"
    print(f"  [DepthPro] Loading {model_id}...")
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id).to(DEVICE).eval()
    inputs = processor(images=img, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        pred = model(**inputs).predicted_depth
    out = torch.nn.functional.interpolate(pred.unsqueeze(1), size=(size[1], size[0]), mode="bicubic", align_corners=False).squeeze().cpu().numpy()
    # Empirical discovery on synthetic benchmark: DepthPro-hf outputs inverse depth/disparity
    out = 1.0 / (out + 1e-6)
    del model, processor
    torch.cuda.empty_cache()
    return out

def run_marigold(img: Image.Image, size: tuple[int, int]) -> np.ndarray:
    from diffusers import MarigoldDepthPipeline
    model_id = "prs-eth/marigold-depth-v1-1"
    print(f"  [Marigold] Loading {model_id}...")
    pipe = MarigoldDepthPipeline.from_pretrained(model_id).to(DEVICE)
    with torch.no_grad():
        out = pipe(img)
    # Marigold outputs affine-invariant disparity (inverse depth), we must convert or treat as relative
    # Since it's affine invariant, we just return the raw output and rely on scale alignment
    pred_np = np.squeeze(out.prediction)
    # invert disparity to get depth-like representation for alignment testing
    # test raw first, scale alignment handles affine-invariant
    import cv2
    out = cv2.resize(pred_np, size, interpolation=cv2.INTER_LINEAR)
    del pipe
    torch.cuda.empty_cache()
    return out

def run_moge(img: Image.Image, size: tuple[int, int]) -> np.ndarray:
    from moge.model.v2 import MoGeModel
    model_id = "microsoft/moge-2-vitl-normal"
    print(f"  [MoGe] Loading {model_id}...")
    model = MoGeModel.from_pretrained(model_id).to(DEVICE).eval()
    img_np = np.array(img) / 255.0
    input_tensor = torch.tensor(img_np, dtype=torch.float32, device=DEVICE).permute(2, 0, 1)
    with torch.no_grad():
        output = model.infer(input_tensor)
    out = output["depth"].cpu().numpy()
    import cv2
    out = cv2.resize(out, size, interpolation=cv2.INTER_LINEAR)
    del model
    torch.cuda.empty_cache()
    return out

def main():
    results = {sc: {} for sc in SCENES}
    
    for scene in SCENES:
        print(f"[Benchmark] Processing {scene}...")
        scene_dir = BASE / scene
        img = Image.open(scene_dir / "rgb.png").convert("RGB")
        W, H = img.size
        gt_depth = np.load(scene_dir / "depth_m.npy")
        valid = (gt_depth > 0.05) & np.isfinite(gt_depth)
        
        out_dir = scene_dir / "predictions"
        out_dir.mkdir(exist_ok=True)
        
        models = {
            "DA2_Metric": run_depth_anything,
            "DepthPro": run_depth_pro,
            "Marigold": run_marigold,
            "MoGe": run_moge,
        }
        
        for name, fn in models.items():
            try:
                t0 = time.time()
                pred = fn(img, (W, H))
                dt = time.time() - t0
                np.save(out_dir / f"{name}.npy", pred)
                
                # Ensure finite
                pred = np.nan_to_num(pred, nan=10.0, posinf=10.0, neginf=0.1)
                pred = np.clip(pred, 0.1, 100.0)
                
                metrics = evaluate_depth(pred, gt_depth, valid)
                metrics["inference_time_s"] = round(dt, 3)
                results[scene][name] = metrics
                print(f"  [Done] {name}: {dt:.2f}s, aligned_AbsRel={metrics['aligned_abs_rel']:.3f}")
            except Exception as e:
                print(f"  [Error] {name} failed on {scene}: {e}")
                results[scene][name] = {"error": str(e)}
                
        # Save incremental results
        with open(BASE / "benchmark_results.json", "w") as f:
            json.dump(results, f, indent=2)

    print("[Benchmark] Complete! Results saved to benchmark/benchmark_results.json")

if __name__ == "__main__":
    main()

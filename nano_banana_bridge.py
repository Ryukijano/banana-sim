#!/usr/bin/env python3
"""Live Nano Banana 3 perception bridge using Google's official Promptable Visual Perception decoders.

Requires:
    export GEMINI_API_KEY=<paid-tier-gemini-key>

Usage:
    .venv/bin/python nano_banana_bridge.py \
        --image fixture/rgb.png \
        --camera fixture/camera.json \
        --out predicted \
        --objects "1:wood-colored support slab,2:blue rectangular block,3:orange rectangular block" \
        --oracle-depth fixture/depth_m.npy
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

from google import genai
import numpy as np
from PIL import Image

import google_perception as gp


def capture(
    image_path: Path,
    camera_path: Path,
    out_dir: Path,
    objects: dict[int, str],
    model_id: str = "gemini-nano-banana-3",
    depth_preset: str = "default_calibrated",
    normal_preset: str = "default_8_anchor",
    oracle_depth_path: Path | None = None,
) -> dict:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Export a paid-tier Gemini API key to run live Nano Banana 3 perception."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image_path, out_dir / "rgb.png")
    shutil.copy2(camera_path, out_dir / "camera.json")

    img = Image.open(image_path).convert("RGB")
    W, H = img.size

    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    # google_perception.run_perception expects module-level client and MODEL_ID
    gp.client = client
    gp.MODEL_ID = model_id

    # 1. Metric depth
    depth_prompt = gp.build_depth_prompt(depth_preset)
    print(f"[nano_banana] Requesting metric depth ({model_id}, preset={depth_preset})...", flush=True)
    depth_res = gp.run_perception(img, depth_prompt, image_size="1K", thinking_level="low")
    depth_rgb = depth_res["image"]
    if depth_rgb is None:
        raise RuntimeError(f"Depth request returned no image: {depth_res.get('text')}")
    print(f"[nano_banana] Depth received in {depth_res.get('latency_s', 0):.1f}s ({depth_rgb.size})", flush=True)
    depth_rgb.save(out_dir / "depth_rgb.png")
    depth_scale = gp.DEPTH_PROMPT_SCALES.get(depth_preset, 1.0)
    depth_m, _t_curve, curve_dist = gp.decode_hilbert_depth(depth_rgb, target_size=(H, W), depth_scale=depth_scale)
    np.save(out_dir / "depth_m.npy", depth_m.astype(np.float32))

    # 2. Camera-space surface normals
    normal_prompt = gp.build_normal_prompt(normal_preset)
    print(f"[nano_banana] Requesting surface normals ({model_id}, preset={normal_preset})...", flush=True)
    normal_res = gp.run_perception(img, normal_prompt, image_size="1K", thinking_level="low")
    normal_rgb = normal_res["image"]
    if normal_rgb is None:
        raise RuntimeError(f"Normals request returned no image: {normal_res.get('text')}")
    print(f"[nano_banana] Normals received in {normal_res.get('latency_s', 0):.1f}s ({normal_rgb.size})", flush=True)
    normal_rgb.save(out_dir / "normals_rgb.png")
    normals_c, _valid_n, _norm_meta = gp.decode_surface_normals(normal_rgb, target_size=(H, W))
    np.save(out_dir / "normals.npy", normals_c.astype(np.float32))

    # 3. Referring segmentation masks
    labels = np.zeros((H, W), dtype=np.int32)
    for obj_id, desc in sorted(objects.items()):
        seg_prompt = gp.prompt_referring_seg(desc)
        print(f"[nano_banana] Requesting mask {obj_id}: {desc!r}...", flush=True)
        seg_res = gp.run_perception(img, seg_prompt, image_size="1K", thinking_level="low")
        seg_rgb = seg_res["image"]
        if seg_rgb is None:
            raise RuntimeError(f"Mask {obj_id} returned no image: {seg_res.get('text')}")
        print(f"[nano_banana] Mask {obj_id} received in {seg_res.get('latency_s', 0):.1f}s", flush=True)
        seg_rgb.save(out_dir / f"mask_{obj_id}_rgb.png")
        mask, _mask_instances = gp.decode_binary_mask(seg_rgb, target_size=(H, W))
        labels[mask] = obj_id
    np.save(out_dir / "labels.npy", labels)

    metrics = {"model_id": model_id, "image_size": [W, H], "depth_scale": depth_scale, "mean_curve_dist": round(float(np.nanmean(curve_dist)), 5)}
    if oracle_depth_path and oracle_depth_path.exists():
        gt = np.load(oracle_depth_path).astype(np.float64)
        valid = (gt > 0.05) & np.isfinite(depth_m) & (depth_m > 0.05)
        if np.any(valid):
            d_pred = depth_m[valid].astype(np.float64)
            d_gt = gt[valid]
            abs_rel = float(np.mean(np.abs(d_pred - d_gt) / d_gt))
            rmse_m = float(np.sqrt(np.mean((d_pred - d_gt) ** 2)))
            ratio = np.maximum(d_pred / d_gt, d_gt / d_pred)
            d1 = float(np.mean(ratio < 1.25))
            metrics["oracle_comparison"] = {
                "valid_px": int(np.sum(valid)),
                "abs_rel": round(abs_rel, 4),
                "rmse_m": round(rmse_m, 4),
                "delta_1_25": round(d1, 4),
            }

    (out_dir / "capture_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("[nano_banana] Capture complete:", json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--camera", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--objects", required=True, help='e.g. "1:wood slab,2:blue block,3:orange block"')
    ap.add_argument("--model", default="gemini-nano-banana-3")
    ap.add_argument("--oracle-depth", default=None)
    args = ap.parse_args()

    objs = {}
    for item in args.objects.split(","):
        k, v = item.split(":", 1)
        objs[int(k.strip())] = v.strip()

    capture(
        Path(args.image),
        Path(args.camera),
        Path(args.out),
        objs,
        model_id=args.model,
        oracle_depth_path=Path(args.oracle_depth) if args.oracle_depth else None,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Physics-usability benchmark: reconstruct each scene x model and prepare inputs for Isaac Sim verification.

Uses RAW model depth outputs (no oracle scale alignment) — the deployable reality.
Oracle labels are used for object separation (segmentation is an orthogonal problem;
SAM2-based separation for real images is a separate stage).
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np

from banana_sim import reconstruct

BASE = Path("benchmark")
SCENES = ["glass_mirrors", "stack_flush", "car_geometry", "room_scale"]
MODELS = ["DA2_Metric", "DepthPro", "Marigold", "MoGe"]


def main() -> None:
    index: dict[str, dict[str, str]] = {}
    for scene in SCENES:
        scene_dir = BASE / scene
        index[scene] = {}
        for model in MODELS:
            pred_path = scene_dir / "predictions" / f"{model}.npy"
            if not pred_path.exists():
                print(f"[skip] {scene}/{model}: no prediction")
                continue

            in_dir = scene_dir / f"phys_in_{model}"
            out_dir = scene_dir / f"phys_out_{model}"
            in_dir.mkdir(exist_ok=True)
            out_dir.mkdir(exist_ok=True)

            shutil.copy2(scene_dir / "rgb.png", in_dir / "rgb.png")
            shutil.copy2(scene_dir / "camera.json", in_dir / "camera.json")
            shutil.copy2(scene_dir / "labels.npy", in_dir / "labels.npy")

            depth = np.load(pred_path).astype(np.float32)
            depth = np.nan_to_num(depth, nan=10.0, posinf=10.0, neginf=0.1)
            depth = np.clip(depth, 0.05, 100.0).astype(np.float32)
            np.save(in_dir / "depth_m.npy", depth)

            rep = reconstruct(in_dir, out_dir, refine_normals=False)
            index[scene][model] = str(out_dir / "physics_proxies.usda")
            print(
                f"[recon] {scene}/{model}: objs={rep['n_objects']} "
                f"tris={rep['mesh_triangles']} max_dim_err={rep['max_dim_err_mm']} mm"
            )

    (BASE / "physics_index.json").write_text(json.dumps(index, indent=2))
    print(f"[done] wrote {BASE / 'physics_index.json'} — run verify_isaac_sim.py on each")


if __name__ == "__main__":
    main()

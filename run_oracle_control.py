#!/usr/bin/env python3
"""Oracle control: reconstruct benchmark scenes from GT depth and verify raw physics."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from banana_sim import reconstruct

BASE = Path("benchmark")
SCENES = ["glass_mirrors", "stack_flush", "car_geometry", "room_scale"]
ISAAC_PY = "/home/aimsgroupuol/AIMSgeneral/IsaacLab/.venv/bin/python"

results = {}
for scene in SCENES:
    sd = BASE / scene
    in_dir = sd / "oracle_in"
    out_dir = sd / "oracle_out"
    in_dir.mkdir(exist_ok=True)
    out_dir.mkdir(exist_ok=True)
    for f in ["rgb.png", "camera.json", "labels.npy", "depth_m.npy", "normals.npy"]:
        if (sd / f).exists():
            shutil.copy2(sd / f, in_dir / f)
    depth = np.load(in_dir / "depth_m.npy").astype(np.float32)
    depth = np.nan_to_num(depth, nan=10.0, posinf=10.0, neginf=0.1)
    depth = np.clip(depth, 0.05, 100.0)
    np.save(in_dir / "depth_m.npy", depth)
    rep = reconstruct(in_dir, out_dir, refine_normals=False)
    print(f"[oracle] {scene}: objs={rep['n_objects']}", flush=True)
    r = subprocess.run(
        [ISAAC_PY, "verify_isaac_sim.py", str(out_dir / "physics_proxies.usda")],
        capture_output=True, timeout=300, env={
            "PATH": "/usr/bin:/bin",
            "LD_PRELOAD": "/lib/aarch64-linux-gnu/libgomp.so.1",
            "OMNI_KIT_ACCEPT_EULA": "YES",
            "HOME": str(Path.home()),
        },
    )
    vj = out_dir / "isaac_sim_verify.json"
    if vj.exists():
        v = json.loads(vj.read_text())
        worst = max((abs(o["dz_mm"]) for o in v["objects"].values() if o["is_rigid"]), default=0.0)
        results[scene] = {"all_stable": v["all_stable"], "max_dz_mm": worst}
        print(f"[oracle-verify] {scene}: all_stable={v['all_stable']} max_dz={worst:.1f}mm", flush=True)
    else:
        results[scene] = {"error": "no verify output", "stderr_tail": r.stderr.decode()[-300:]}
        print(f"[oracle-verify] {scene}: FAILED to produce output", flush=True)

(BASE / "oracle_control.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))

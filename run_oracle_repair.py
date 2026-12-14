#!/usr/bin/env python3
"""Oracle repair control: repair oracle reconstructions and verify."""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from banana_sim import repair_scene

BASE = Path("benchmark")
SCENES = ["glass_mirrors", "stack_flush", "car_geometry", "room_scale"]
ISAAC_PY = "/home/aimsgroupuol/AIMSgeneral/IsaacLab/.venv/bin/python"
ENV = {
    "PATH": "/usr/bin:/bin",
    "LD_PRELOAD": "/lib/aarch64-linux-gnu/libgomp.so.1",
    "OMNI_KIT_ACCEPT_EULA": "YES",
    "HOME": str(Path.home()),
}

results = {}
for scene in SCENES:
    out_dir = BASE / scene / "oracle_out"
    entry = {"attempts": []}
    for tol in [0.02, 0.05, 0.1, 0.2, 0.4]:
        repair_scene(out_dir, snap_tol_m=tol)
        usda = out_dir / "physics_proxies_repaired.usda"
        subprocess.run([ISAAC_PY, "verify_isaac_sim.py", str(usda)], capture_output=True, timeout=300, env=ENV)
        vj = out_dir / "isaac_sim_verify.json"
        if not vj.exists():
            entry["attempts"].append({"tol": tol, "error": "no output"})
            continue
        v = json.loads(vj.read_text())
        worst = max((abs(o["dz_mm"]) for o in v["objects"].values() if o["is_rigid"]), default=0.0)
        rr = json.loads((out_dir / "repair_report.json").read_text())
        entry["attempts"].append({"tol": tol, "all_stable": v["all_stable"], "max_dz_mm": round(worst, 1), "n_corr": rr["n_corrections"]})
        print(f"[oracle-repair] {scene} tol={tol}: stable={v['all_stable']} max_dz={worst:.1f}mm corr={rr['n_corrections']}", flush=True)
        if v["all_stable"]:
            entry["repaired_at_tol"] = tol
            break
    entry["final_stable"] = any(a.get("all_stable") for a in entry["attempts"])
    results[scene] = entry

(BASE / "oracle_repair_control.json").write_text(json.dumps(results, indent=2))
print("=== ORACLE REPAIR SUMMARY ===")
for s in SCENES:
    e = results[s]
    print(f"{s}: {'stable@' + str(e.get('repaired_at_tol')) if e['final_stable'] else 'FAIL'}")

#!/usr/bin/env python3
"""Adaptive verify-repair loop: escalate snap tolerance until Isaac Sim reports stability.

For each scene x model reconstruction:
    for tol in ladder: repair -> export -> verify in Isaac Sim -> stop at first all_stable
Also runs the oracle reconstruction as a control (expect stability at minimal tolerance).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

BASE = Path("benchmark")
SCENES = ["glass_mirrors", "stack_flush", "car_geometry", "room_scale"]
MODELS = ["DA2_Metric", "DepthPro", "Marigold", "MoGe"]
TOL_LADDER = [0.02, 0.05, 0.1, 0.2, 0.4]
ISAAC_PY = "/home/aimsgroupuol/AIMSgeneral/IsaacLab/.venv/bin/python"

import os
os.environ["LD_PRELOAD"] = "/lib/aarch64-linux-gnu/libgomp.so.1"
os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"

sys.path.insert(0, str(Path(__file__).parent))
from banana_sim import repair_scene  # noqa: E402


def verify(usda: Path) -> dict | None:
    out = subprocess.run(
        [ISAAC_PY, "verify_isaac_sim.py", str(usda)],
        capture_output=True, timeout=300,
    )
    vjson = usda.parent / "isaac_sim_verify.json"
    # verify_isaac_sim writes next to the usda (parent dir); for repaired usda the name collides,
    # so read whatever it wrote and return it
    if vjson.exists():
        r = json.loads(vjson.read_text())
        vjson.unlink()
        return r
    return None


def main() -> None:
    results: dict = {}
    for scene in SCENES:
        results[scene] = {}
        for model in MODELS:
            out_dir = BASE / scene / f"phys_out_{model}"
            if not (out_dir / "report.json").exists():
                continue
            entry = {"attempts": []}
            t0 = time.time()
            for tol in TOL_LADDER:
                repair_scene(out_dir, snap_tol_m=tol)
                usda = out_dir / "physics_proxies_repaired.usda"
                r = verify(usda)
                if r is None:
                    entry["attempts"].append({"tol": tol, "error": "verify_failed"})
                    continue
                rep = json.loads((out_dir / "repair_report.json").read_text())
                att = {
                    "tol": tol,
                    "all_stable": r["all_stable"],
                    "n_corrections": rep["n_corrections"],
                    "max_abs_dz_mm": max(
                        (abs(o["dz_mm"]) for o in r["objects"].values() if o["is_rigid"]),
                        default=0.0,
                    ),
                }
                entry["attempts"].append(att)
                print(f"[loop] {scene}/{model} tol={tol}: stable={r['all_stable']} max_dz={att['max_abs_dz_mm']:.1f}mm corr={rep['n_corrections']}", flush=True)
                if r["all_stable"]:
                    entry["repaired_at_tol"] = tol
                    break
            entry["wall_time_s"] = round(time.time() - t0, 1)
            entry["final_stable"] = any(a.get("all_stable") for a in entry["attempts"])
            results[scene][model] = entry

    (BASE / "repair_loop_results.json").write_text(json.dumps(results, indent=2))
    print("\n=== SUMMARY ===")
    for scene in SCENES:
        row = []
        for model in MODELS:
            e = results[scene].get(model, {})
            if e.get("final_stable"):
                row.append(f"{model}: stable@{e['repaired_at_tol']}m")
            else:
                row.append(f"{model}: FAIL")
        print(f"{scene}: " + " | ".join(row))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Analyze repair-loop results: before/after stability + geometric cost of repair.

The honest metric is the Pareto tradeoff: how much geometric correction (mm of object
translation) was required to achieve physical stability. Repair reports are regenerated
deterministically at each combo's winning tolerance (CPU-only, no Isaac needed).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

BASE = Path("benchmark")
SCENES = ["glass_mirrors", "stack_flush", "car_geometry", "room_scale"]
MODELS = ["DA2_Metric", "DepthPro", "Marigold", "MoGe"]

import sys
sys.path.insert(0, str(Path(__file__).parent))
from banana_sim import repair_scene  # noqa: E402


def main() -> None:
    loop = json.loads((BASE / "repair_loop_results.json").read_text())
    rows = []
    for scene in SCENES:
        for model in MODELS:
            e = loop.get(scene, {}).get(model)
            if e is None:
                continue
            out_dir = BASE / scene / f"phys_out_{model}"
            row = {
                "scene": scene,
                "model": model,
                "final_stable": e["final_stable"],
                "repaired_at_tol": e.get("repaired_at_tol"),
                "n_attempts": len(e["attempts"]),
                "first_attempt_max_dz_mm": e["attempts"][0].get("max_abs_dz_mm"),
            }
            if e.get("repaired_at_tol") is not None:
                # regenerate correction stats at the winning tolerance deterministically
                rep = repair_scene(out_dir, snap_tol_m=float(e["repaired_at_tol"]))
                rr = json.loads((out_dir / "repair_report.json").read_text())
                mags = [abs(c["dz_mm"]) for c in rr["corrections"]]
                row["n_corrections"] = rr["n_corrections"]
                row["total_correction_mm"] = round(float(np.sum(mags)), 1)
                row["max_correction_mm"] = round(float(np.max(mags)), 1) if mags else 0.0
            rows.append(row)

    (BASE / "repair_analysis.json").write_text(json.dumps(rows, indent=2))

    # markdown table
    lines = ["| scene | model | stable after repair | at tol (m) | corrections | total corr. (mm) | max corr. (mm) |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["final_stable"]:
            lines.append(
                f"| {r['scene']} | {r['model']} | YES | {r['repaired_at_tol']} | "
                f"{r.get('n_corrections', 0)} | {r.get('total_correction_mm', 0)} | {r.get('max_correction_mm', 0)} |"
            )
        else:
            lines.append(f"| {r['scene']} | {r['model']} | NO | — | — | — | — |")
    table = "\n".join(lines)
    (BASE / "repair_table.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()

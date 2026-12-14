#!/usr/bin/env python3
"""Verify BananaSim OpenUSD physics_proxies.usda in Isaac Sim 6.2 headless.

Run read-only against the existing IsaacLab venv (no packages installed or modified):
    LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1 OMNI_KIT_ACCEPT_EULA=YES \
        /home/aimsgroupuol/AIMSgeneral/IsaacLab/.venv/bin/python \
        verify_isaac_sim.py demo/physics_proxies.usda
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from isaacsim import SimulationApp

usda_path = Path(sys.argv[1]).resolve()
out_json = usda_path.parent / "isaac_sim_verify.json"

sim_app = SimulationApp({"headless": True})

import omni.timeline
import omni.usd
from pxr import UsdGeom, UsdPhysics

ctx = omni.usd.get_context()
ok = ctx.open_stage(str(usda_path))
if not ok:
    sim_app.close()
    raise RuntimeError(f"Failed to open stage: {usda_path}")

stage = ctx.get_stage()
xform_cache = UsdGeom.XformCache()

rigid_prims = []
static_prims = []
for prim in stage.Traverse():
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        rigid_prims.append(prim)
    elif prim.HasAPI(UsdPhysics.CollisionAPI):
        static_prims.append(prim)


def get_pos(prim, cache):
    m = cache.GetLocalToWorldTransform(prim)
    t = m.ExtractTranslation()
    return [float(t[0]), float(t[1]), float(t[2])]


init_pos = {str(p.GetPath()): get_pos(p, xform_cache) for p in rigid_prims + static_prims}

timeline = omni.timeline.get_timeline_interface()
timeline.play()
for _ in range(120):
    sim_app.update()
timeline.stop()

xform_cache.Clear()
final_pos = {str(p.GetPath()): get_pos(p, xform_cache) for p in rigid_prims + static_prims}

# Support-relative floor test: rigid bodies must not end up below the lowest
# static collider's bottom minus a generous margin (scale-agnostic).
static_bottoms = []
for p in static_prims:
    path = str(p.GetPath())
    static_bottoms.append(final_pos[path][2] - 0.5)  # center z minus generous half-height margin
floor_z = min(static_bottoms) - 0.5 if static_bottoms else -1e9

results = {
    "usda": str(usda_path),
    "n_static_colliders": len(static_prims),
    "n_rigid_bodies": len(rigid_prims),
    "steps": 120,
    "floor_reference_z": round(floor_z, 4),
    "objects": {},
    "all_stable": True,
}

for p in rigid_prims + static_prims:
    path = str(p.GetPath())
    p0 = init_pos[path]
    p1 = final_pos[path]
    dz_mm = (p1[2] - p0[2]) * 1000.0
    fell_through = p.HasAPI(UsdPhysics.RigidBodyAPI) and p1[2] < floor_z
    stable = (not fell_through) and (abs(dz_mm) < 25.0)
    if not stable:
        results["all_stable"] = False
    results["objects"][path] = {
        "is_rigid": p.HasAPI(UsdPhysics.RigidBodyAPI),
        "init_pos_m": [round(x, 5) for x in p0],
        "final_pos_m": [round(x, 5) for x in p1],
        "dz_mm": round(dz_mm, 3),
        "stable": stable,
    }

out_json.write_text(json.dumps(results, indent=2))
print("[isaac_sim_verify]", json.dumps(results, indent=2))

sim_app.close()
if not results["all_stable"]:
    sys.exit(1)

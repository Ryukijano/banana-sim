#!/usr/bin/env python3
"""Generate the 4 adversarial depth-estimation scenes."""
from pathlib import Path
from banana_sim import generate_fixture

scenes = ["glass_mirrors", "stack_flush", "car_geometry", "room_scale"]
for sc in scenes:
    print(f"[scenes] Generating {sc}...")
    out_dir = Path("benchmark") / sc
    # room_scale benefits from higher res, but let's keep them all uniform at 480x360 for better detail
    generate_fixture(out_dir, width=480, height=360, scene_type=sc)
print("[scenes] Done!")

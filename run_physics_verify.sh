#!/bin/bash
export LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1
export OMNI_KIT_ACCEPT_EULA=YES
PY=/home/aimsgroupuol/AIMSgeneral/IsaacLab/.venv/bin/python

for scene in glass_mirrors stack_flush car_geometry room_scale; do
  for model in DA2_Metric DepthPro Marigold MoGe; do
    usda="benchmark/${scene}/phys_out_${model}/physics_proxies.usda"
    if [ -f "$usda" ]; then
      echo "=== ${scene}/${model} ==="
      $PY verify_isaac_sim.py "$usda" > /dev/null 2>&1
      if [ -f "benchmark/${scene}/phys_out_${model}/isaac_sim_verify.json" ]; then
        python3 -c "
import json
r = json.load(open('benchmark/${scene}/phys_out_${model}/isaac_sim_verify.json'))
print('${scene}/${model}: all_stable=', r['all_stable'], 'n_rigid=', r['n_rigid_bodies'])
"
      else
        echo "${scene}/${model}: VERIFICATION FAILED TO RUN"
      fi
    fi
  done
done
echo "ALL DONE"

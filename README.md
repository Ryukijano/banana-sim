# BananaSim — Generative perception to interactive simulation

Deterministic geometry compiler, official Google Nano Banana 3 perception integration, and Isaac Sim 6.2 physics verification.

## Quick Start for Gemini Task Mode

This repository is designed to run inside the **Gemini App Task Mode** on macOS using **Connected Folders**. See [TASKS.md](TASKS.md) for exact copy-paste prompts.

1. Clone this repository locally.
2. Open the Gemini app, switch the toggle from **Chat** to **Task**.
3. Click the **Folders** chip and connect your local clone of this repo.
4. Ask Gemini to execute the prompts in `TASKS.md` (it will use Nano Banana 3 to generate the required PNGs into `predicted/`).
5. Run the local reconstruction and physics verification:
   ```bash
   # Requires Python 3.12+ (or use uv venv)
   uv venv .venv
   uv pip install --python .venv/bin/python "google-genai>=3.8.0" numpy pillow scipy trimesh matplotlib
   .venv/bin/python banana_sim.py reconstruct predicted predicted_scene --refine-normals
   ```

## Repository Contents

- `banana_sim.py` — CPU-based deterministic geometry compiler (back-projection, normal-guided depth refinement, object separation, GLB/OpenUSD export).
- `google_perception.py` — Exact Apache-2.0 extraction of Google's official Nano Banana 3 prompts, Hilbert/Barron depth decoder, normals decoder, and mask decoders.
- `nano_banana_bridge.py` — Live Gemini API client for automated capture.
- `verify_isaac_sim.py` — Headless Isaac Sim 6.2 physics verification script.
- `fixture/` — Controlled synthetic test scene (`rgb.png`, oracle `depth_m.npy`, `camera.json`, `labels.npy`, `normals.npy`).
- `demo/` — Verified oracle reconstruction (`observed.glb`, `physics_proxies.usda`, `isaac_sim_verify.json`).

## Selftest

Run the fully offline controlled test:
```bash
.venv/bin/python banana_sim.py selftest .
```
(Generates `fixture/`, reconstructs oracle depth to `demo/` with <7mm error, and verifies normal-guided refinement cuts 10mm noise to <2mm RMSE).

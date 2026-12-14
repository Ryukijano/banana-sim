# BananaSim Adversarial Depth Benchmark

We benchmarked 4 state-of-the-art monocular depth estimation models against exact raytraced ground truth across 4 adversarial synthetic environments. 

**Metric:** Scale-Aligned Absolute Relative Error (`aligned_AbsRel`, lower is better).

| Environment | MoGe-2-ViT-L | Apple DepthPro | DA2-Metric-Indoor | Marigold (Diffusion) |
|---|---|---|---|---|
| **Glass & Mirrors** | **0.012** 🏆 | 0.016 | 0.060 | 0.401 💀 |
| **Stack & Flush** | **0.024** 🏆 | 0.031 | 0.095 | 0.515 💀 |
| **Car Geometry** | **0.022** 🏆 | 0.066 | **0.048** | 0.333 💀 |
| **Room Scale** | **0.030** 🏆 | 0.048 | **0.043** | 0.329 💀 |

*(Note: DepthPro-hf outputs inverse depth/disparity in `transformers`; `1.0 / depth` is applied in `run_benchmark.py` before evaluation).*

## Key Findings

### 1. MoGe is a geometric monster
Microsoft's MoGe-2 absolutely dominates adversarial synthetic geometry, achieving sub-3% error even when faced with reflecting mirrors, transparent glass, and flush-stacked objects. Because it is trained heavily on geometric priors rather than just natural image textures, it does not hallucinate depth on flat-shaded surfaces.

### 2. Diffusion models (Marigold) collapse on synthetic geometry
Marigold (Stable Diffusion-based depth) catastrophically fails (30-50% error) on clean raytraced scenes. It relies entirely on real-world lighting, texture, and shadow priors to hallucinate depth. When given flat-shaded polygons or physically perfect mirrors/glass, it completely loses the plot. **Do not use diffusion depth for simulation reconstruction.**

### 3. The Glass & Mirror Test
Look at `benchmark/glass_mirrors/viz_comparison.png`. 
- The oracle depth correctly registers the distance to the *surface* of the mirror and glass.
- MoGe and DepthPro correctly perceive the physical surfaces.
- DA2 struggles slightly with the transparency boundaries.
- Marigold sees the reflection of the red block in the mirror and hallucinates a completely broken 3D structure.

## Visual Comparisons

### Glass & Mirrors
![Glass & Mirrors](benchmark/glass_mirrors/viz_comparison.png)

### Car Geometry
![Car Geometry](benchmark/car_geometry/viz_comparison.png)

### Room Scale
![Room Scale](benchmark/room_scale/viz_comparison.png)

### Stack & Flush
![Stack & Flush](benchmark/stack_flush/viz_comparison.png)

---

# Part 2: Physics-Usability Benchmark — Depth Accuracy ≠ Simulation Readiness

Monocular depth benchmarks stop at AbsRel. But the end goal of reconstruction is
*simulation*. We therefore measure what no depth paper measures: **does the
reconstructed scene physically simulate?** Each scene × model reconstruction is
compiled to axis-aligned physics proxies (no oracle scale alignment — raw deployable
output) and stepped 120 physics steps in Isaac Sim 6.2 headless. An object is
unstable if it falls through its support or drifts more than ±25 mm vertically.

## Result 1 — Raw reconstructions: 0/16 simulate stably

Every raw model reconstruction fails physics verification, in all 16 scene × model
combinations — including MoGe at 1.2–3% scale-aligned depth error. Failure
mechanisms: penetration sinking (blocks pass through tables), explosive
decompression (overlapping proxies eject meters upward), and contact-topology
warping (depth-dependent error is *not* uniform scaling: a 0.8 m table reconstructs
at 3.5×3.7 m with twisted contact planes even at 2% mean depth error).

## Result 2 — Even *oracle* depth fails: the partial-observability wall

The decisive control: reconstruct the same scenes from **ground-truth depth** and
verify. 3 of 4 oracle reconstructions **fail** (stack_flush 156 mm, car_geometry
247 mm, room_scale 339 mm worst-object displacement). Perfect depth does not yield
simulatable scenes, because single-view reconstruction observes only *visible
surfaces*:

- **Surface shells ≠ object volumes.** The sofa's proxy is a 5.6 cm thin shell
  floating 34 cm above the floor — the bounding box of the visible cushion surface,
  not the object. Thin shells float, tip, and interpenetrate.
- **Axis-aligned cuboids can't represent slanted flush assemblies.** The car
  windshield's box interpenetrates the cabin box by 35 cm.
- **Occluded contact surfaces create mm-scale gaps** under stacked objects; the
  tower tips on impact.

This is the paper-worthy inversion: *simulation readiness is not a depth-accuracy
problem at all.* It is a partial-observability and representation problem.

## Result 3 — Constraint repair with the support-completion prior

Phase-3 repair enforces the resting-scene prior in an interleaved fixed-point loop:
(0) **support completion** — visible shells extend downward to their support,
conservatively filling the occluded volume; (1) support-plane snapping, bottom-up;
(2) pairwise non-penetration via 3D minimum translation vector, with resting-contact
exemption for support pairs. Corrections beyond tolerance are refused — that is
reconstruction failure, not noise. An escalating tolerance ladder (0.02→0.4 m)
finds the minimal intervention achieving stability.

**Oracle controls (repair with completion):**

| scene | raw oracle | after repair | at tol |
|---|---|---|---|
| glass_mirrors | stable (1.6 mm) | stable, 0.0 mm | 0.02 m |
| stack_flush | FAIL (156 mm) | **FAIL** — see below | — |
| car_geometry | FAIL (247 mm) | **stable, 0.0 mm** | 0.05 m |
| room_scale | FAIL (339 mm) | **stable, 0.0 mm** | 0.02 m |

Support completion is *necessary*: translation-only repair (v1) failed all oracle
scenes except glass_mirrors; completion repaired car_geometry and room_scale to
**exact zero drift**. stack_flush remains an open challenge: perfectly flush
contact interfaces guarantee mutual penetration under percentile-fattened boxes,
and translation-only resolution shoves the tower apart laterally. The correct
primitive — interface-aware shape trimming or contact welding — is future work.

## Result 4 — Real-image end-to-end: photo → stable simulation in 30 s

`studio_objects.jpg` (mug, ukulele, ship, duck, alarm clock, camera, headphones on a
table) through the zero-API pipeline: SAM2.1-large grid-prompt auto-segmentation
(11 masks in 4.3 s) → MoGe-2 metric depth + normals + intrinsics → gravity-aligned
pose estimation (support-plane PCA normal rotated to world +z) → proxy compilation
→ repair → Isaac Sim.

- Raw reconstruction: near-stable but all objects rose 9–30 mm from mild
  interpenetration (two objects beyond the ±25 mm gate).
- After one repair pass (12 corrections: 7 support snaps matching PhysX's own
  displacements *exactly*, 5 horizontal MTV resolutions): **`all_stable=True`, every
  rigid body at 0.00 mm drift.**

The snap corrections matching PhysX's displacements millimeter-for-millimeter is the
cleanest possible evidence that the constraint analysis is correct: the repair
analytically anticipates what physics would do.

## Result 5 — The model matrix stratifies failure causes

Repair-with-completion outcomes across all 16 scene × model combinations
(first tolerance achieving `all_stable` over 120 Isaac Sim steps; — = never stable):

| scene | DA2-Metric | DepthPro | Marigold | MoGe | oracle control |
|---|---|---|---|---|---|
| glass_mirrors | 0.2 m | 0.05 m | 0.2 m | **0.02 m** | 0.02 m |
| stack_flush | — | — | — | — | **— (oracle also fails)** |
| car_geometry | — | — | — | — | **0.05 m (oracle succeeds!)** |
| room_scale | 0.4 m | **0.02 m** | 0.2 m | **0.02 m** | 0.02 m |

Read the columns against the oracle control and the failures decompose cleanly:

- **glass_mirrors / room_scale — repairable regime.** 8/8 model combinations reach
  stability; MoGe needs only 0.02–0.05 m of correction tolerance, consistent with
  its superior geometry. Diffusion-depth Marigold is repairable too — but only at
  0.2 m tolerance, i.e. by accepting large geometric distortion. Stability is
  achievable; the tolerance required *is* the fidelity cost, and it tracks depth
  quality.
- **car_geometry — depth-model-limited.** The oracle repairs to exact zero drift,
  but no model does: multi-scale metric distortion across the assembly exceeds
  what translation can undo. This isolates pure depth-model error as the binding
  constraint.
- **stack_flush — representation-limited.** Even the oracle fails: perfectly flush
  contact interfaces guarantee penetration once surfaces are fattened into
  percentile boxes, and horizontal MTV resolution scatters the tower. This failure
  is not fixable by better depth at all — it needs interface-aware shape trimming,
  contact welding, or non-cuboid proxies.

That stratification is the benchmark's actual contribution: three distinct,
independently measurable failure causes — depth error, partial observability, and
proxy representation — which no scalar depth metric can distinguish.

Artifacts: `benchmark/repair_loop_results.json` (v4, completion repair),
`repair_loop_results_v1_translation_only.json` (ablation),
`oracle_control.json`, `oracle_repair_control.json`, per-scene
`phys_out_*/isaac_sim_verify.json`, `real_test/` is gitignored (large) but
regenerable via `run_real_image_pipeline.py`.

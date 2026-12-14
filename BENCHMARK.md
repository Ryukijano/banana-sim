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

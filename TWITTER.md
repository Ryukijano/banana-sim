# X/Twitter Thread — BananaSim Physics-Usability Benchmark (updated with Part 2)

---

🚨 We benchmarked whether SOTA monocular depth reconstruction actually *simulates*. Not AbsRel — physics. The answer inverts everything the depth literature optimizes for. 🧵👇

**1/6** We built 4 adversarial raytraced environments — true mirror reflections, transparent glass, perfectly flush stacked objects, multi-scale room/car geometry — with mathematically exact ground truth, and compiled reconstructions into Isaac Sim physics scenes.

**2/6** First, depth accuracy: Microsoft's MoGe-2 is a geometric monster 🏆 — sub-3% scale-aligned error even on mirrors and glass. Diffusion-based Marigold collapses (30-50% error): it hallucinates depth from lighting/texture, so flat-shaded geometry breaks it. Apple's DepthPro-HF secretly outputs inverse depth — raw error 54%, inverted 1.6%. You only catch that with controlled ground truth.

**3/6** Then the physics: **0 of 16 raw reconstructions simulate stably.** Even MoGe at 1.2% depth error. Blocks sink through tables, overlapping proxies explode meters upward, contact planes warp. Depth accuracy ≠ simulation readiness.

**4/6** The killer control: reconstructing from *perfect oracle depth* also fails in 3 of 4 scenes. Why? Single-view reconstruction only sees visible surfaces. The sofa's proxy is a 5.6cm paper-thin shell floating 34cm above the floor — the bounding box of the visible cushion, not the object. Simulation readiness is not a depth problem at all. It's a partial-observability problem.

**5/6** The fix is physics priors, not better depth: scenes are photographed at rest, so every object extends down to its support. Support completion + snapping + non-penetration repair brings oracle scenes to exact 0.0mm stability. On a real photo (SAM2 + MoGe, no API), the repaired scene simulates with every object at 0.00mm drift — and the corrections match PhysX's own displacements millimeter-for-millimeter.

**6/6** Open challenge: perfectly flush-stacked objects resist repair even with oracle depth — fattened boxes guarantee penetration at flush interfaces, and translations shove the tower apart. Interface-aware trimming or contact welding needed. Multiview or it didn't happen.

Full code, scenes, depth maps, physics verification reports — all open:
🔗 https://github.com/Ryukijano/banana-sim


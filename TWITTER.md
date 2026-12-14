# X/Twitter Thread Draft

🚨 We benchmarked SOTA monocular depth models (Apple DepthPro, Microsoft MoGe, Marigold, Depth-Anything-V2) against exact raytraced geometry. 
The results are wild. 🧵👇

1/4 We built 4 adversarial synthetic environments: true mirror reflections, transparent glass, perfectly flush object stacks, and multi-scale room/car geometry. No boring flat walls. We compared model outputs to mathematically perfect ground truth.

2/4 Microsoft’s MoGe-2 is an absolute geometric monster. 🏆 It achieved sub-3% error across the board—even accurately predicting the physical surface of a mirror while it was actively reflecting another object. It relies purely on geometric priors, not texture/lighting hacks.

3/4 Apple DepthPro has a secret: the HuggingFace implementation outputs inverse depth (disparity), not metric depth. Raw error was 54%. Taking 1/depth dropped it to 1.6%. You only catch critical pipeline flaws like this with controlled physical benchmarks.

4/4 Diffusion-based depth (Marigold) completely collapses on clean geometry (30-50% error). It relies entirely on real-world lighting/texture to hallucinate depth. Give it a flat-shaded polygon or a true mirror and it breaks. Don't use diffusion models for sim-to-real reconstruction.

The exact raytraced scenes, `.npy` depth maps, and evaluation code are fully open-source.
🔗 https://github.com/Ryukijano/banana-sim

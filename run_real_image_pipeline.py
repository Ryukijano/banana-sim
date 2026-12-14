#!/usr/bin/env python3
"""Real-image end-to-end pipeline: photo -> SAM2 masks + MoGe depth/intrinsics -> physics scene.

Zero API dependency. SAM2 segments salient objects via grid-prompt sampling with IoU-based
greedy NMS dedup; MoGe-2 provides metric depth, surface normals, and camera intrinsics;
BananaSim compiles axis-aligned physics proxies. Output is a standard pipeline input dir +
reconstruction, ready for verify_isaac_sim.py.

Usage:
    .venv/bin/python run_real_image_pipeline.py --image real_images/studio_objects.jpg --out real_test/studio
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def sam2_autosegment(img: Image.Image, grid_n: int = 12, max_dim: int = 1024) -> list[dict]:
    """Grid-prompt SAM2 segmentation with IoU-based greedy dedup.

    Returns list of {"mask": HxW bool, "area": int, "score": float} sorted by area desc.
    """
    from transformers import Sam2Model, Sam2Processor

    W, H = img.size
    print(f"  [sam2] loading facebook/sam2.1-hiera-large on {DEVICE}...")
    model = Sam2Model.from_pretrained("facebook/sam2.1-hiera-large").to(DEVICE).eval()
    processor = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-large")

    xs = np.linspace(0.04 * W, 0.96 * W, grid_n)
    ys = np.linspace(0.04 * H, 0.96 * H, grid_n)
    grid = np.array([(x, y) for y in ys for x in xs], dtype=np.float32)

    candidates: list[dict] = []
    t0 = time.time()
    bs = 16
    for i0 in range(0, len(grid), bs):
        chunk = grid[i0:i0 + bs]
        input_points = [[[[float(x), float(y)]] for (x, y) in chunk]]
        input_labels = [[[1] for _ in chunk]]
        inputs = processor(
            images=img,
            input_points=input_points,
            input_labels=input_labels,
            return_tensors="pt",
        ).to(DEVICE)
        with torch.no_grad():
            out = model(**inputs, multimask_output=True)
        # out.pred_masks: (1, n_points, n_masks, h, w); out.iou_scores: (1, n_points, n_masks)
        masks = out.pred_masks[0].float().cpu().numpy()   # (npts, nmasks, h, w)
        scores = out.iou_scores[0].cpu().numpy()          # (npts, nmasks)
        # upscale mask dims to original image size if needed
        mh, mw = masks.shape[-2], masks.shape[-1]
        for pi in range(masks.shape[0]):
            best = int(np.argmax(scores[pi]))
            m = masks[pi, best] > 0.0
            if (mh, mw) != (H, W):
                m_img = Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)
                m = np.array(m_img) > 0
            area = int(m.sum())
            if area < 0.005 * W * H or area > 0.95 * W * H:
                continue
            candidates.append({"mask": m, "area": area, "score": float(scores[pi, best])})
    print(f"  [sam2] {len(grid)} grid points -> {len(candidates)} raw candidates in {time.time()-t0:.1f}s")

    # greedy NMS dedup: highest score first, drop masks overlapping an accepted one
    candidates.sort(key=lambda c: -c["score"])
    accepted: list[dict] = []
    for c in candidates:
        dup = False
        for a in accepted:
            inter = (c["mask"] & a["mask"]).sum()
            union = (c["mask"] | a["mask"]).sum()
            if union > 0 and inter / union > 0.5:
                dup = True
                break
            # also drop if mostly contained in an accepted mask
            if inter / max(c["area"], 1) > 0.85:
                dup = True
                break
        if not dup:
            accepted.append(c)
    accepted.sort(key=lambda c: -c["area"])
    print(f"  [sam2] {len(accepted)} distinct masks after NMS dedup")
    del model
    torch.cuda.empty_cache()
    return accepted


def moge_infer(img: Image.Image) -> dict:
    from moge.model.v2 import MoGeModel
    print(f"  [moge] loading microsoft/moge-2-vitl-normal on {DEVICE}...")
    model = MoGeModel.from_pretrained("microsoft/moge-2-vitl-normal").to(DEVICE).eval()
    img_np = np.array(img) / 255.0
    t = torch.tensor(img_np, dtype=torch.float32, device=DEVICE).permute(2, 0, 1)
    with torch.no_grad():
        out = model.infer(t)
    result = {k: v.cpu().numpy() for k, v in out.items() if isinstance(v, torch.Tensor)}
    print(f"  [moge] output keys: {sorted(result.keys())}")
    del model
    torch.cuda.empty_cache()
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid", type=int, default=12)
    ap.add_argument("--max-objects", type=int, default=12)
    args = ap.parse_args()

    out_dir = Path(args.out)
    in_dir = out_dir / "pipeline_in"
    recon_dir = out_dir / "recon"
    in_dir.mkdir(parents=True, exist_ok=True)
    recon_dir.mkdir(parents=True, exist_ok=True)

    img = Image.open(args.image).convert("RGB")
    W, H = img.size
    print(f"[pipeline] {args.image}: {W}x{H}")

    masks = [c for c in sam2_autosegment(img, grid_n=args.grid) if c["score"] > 0.5][: args.max_objects]
    moge_out = moge_infer(img)

    depth = moge_out["depth"].astype(np.float32)
    # resize depth to original size if needed
    if depth.shape != (H, W):
        import cv2
        depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_LINEAR)
    depth = np.nan_to_num(depth, nan=10.0, posinf=10.0, neginf=0.1)
    depth = np.clip(depth, 0.05, 100.0).astype(np.float32)

    # intrinsics from MoGe (3x3, in pixels wrt its inference resolution) -- rescale to original
    # MoGe intrinsics are in normalized image coords (cx=cy=0.5): convert to pixels
    intr = moge_out.get("intrinsics")
    if intr is not None:
        Kn = intr.astype(np.float64)
        fx, fy = float(Kn[0, 0]) * W, float(Kn[1, 1]) * H
        cx, cy = float(Kn[0, 2]) * W, float(Kn[1, 2]) * H
    else:
        fx = fy = float(max(W, H))
        cx, cy = W / 2.0, H / 2.0
    print(f"  [intrinsics] fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f}")

    # labels: largest mask -> id 1 (support heuristic); rest ascending
    labels = np.zeros((H, W), dtype=np.int32)
    label_names: dict[str, str] = {}
    for i, c in enumerate(masks):
        mid = i + 1
        # do not overwrite earlier (larger) masks
        write = (labels == 0) & c["mask"]
        labels[write] = mid
        nm = "support_surface" if i == 0 else f"object_{mid}"
        label_names[str(mid)] = nm
        print(f"  [mask {mid}] {nm}: area={c['area']} score={c['score']:.3f}")

    img.save(in_dir / "rgb.png")
    np.save(in_dir / "depth_m.npy", depth)
    np.save(in_dir / "labels.npy", labels)
    if "normal" in moge_out:
        nrm = moge_out["normal"].astype(np.float32)
        if nrm.shape[-2:] != (H, W):
            import cv2
            nrm = np.stack([cv2.resize(nrm[..., c], (W, H)) for c in range(3)], axis=-1)
        np.save(in_dir / "normals.npy", nrm)
    # --- gravity-aligned pose: fit support plane in camera frame, rotate normal to world +z ---
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    support_mask = labels == 1
    if support_mask.sum() < 200:
        support_mask = labels == 0  # fall back to unlabeled background
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    rays = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1)
    pts_c = rays * depth[..., None]
    sp = pts_c[support_mask]
    sp = sp[np.all(np.isfinite(sp), axis=1)]
    centroid = sp.mean(axis=0)
    cov = np.cov((sp - centroid).T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    n = eigvecs[:, 0]  # smallest-variance direction = plane normal
    if n[2] > 0:
        n = -n  # normal should point back toward the camera (up off the table)
    n = n / np.linalg.norm(n)
    # rotation R mapping n -> world +z via Rodrigues
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(n, z)
    c = float(np.clip(np.dot(n, z), -1.0, 1.0))
    if np.linalg.norm(v) < 1e-8:
        R_wc = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R_wc = np.eye(3) + vx + vx @ vx * ((1.0 - c) / (np.linalg.norm(v) ** 2))
    # translation: support plane centroid lands at world z = 0 (center x/y too)
    cw = R_wc @ centroid
    t_wc = np.array([-cw[0], -cw[1], -cw[2]])
    tilt_deg = float(np.degrees(np.arccos(np.clip(np.dot(n, z), -1, 1))))
    print(f"  [pose] support-plane normal cam-space = [{n[0]:.3f},{n[1]:.3f},{n[2]:.3f}], tilt = {tilt_deg:.1f} deg")

    (in_dir / "camera.json").write_text(json.dumps({
        "width": W, "height": H,
        "K": K.tolist(),
        "R_wc": R_wc.tolist(),
        "t_wc": t_wc.tolist(),
        "convention": "z_depth",
        "label_names": label_names,
    }, indent=2))

    # visualize segmentation overlay
    overlay = np.array(img).copy()
    rng = np.random.default_rng(0)
    for i, c in enumerate(masks):
        color = rng.integers(80, 255, 3)
        overlay[c["mask"]] = (0.55 * overlay[c["mask"]] + 0.45 * color).astype(np.uint8)
    Image.fromarray(overlay).save(out_dir / "seg_overlay.png")

    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from banana_sim import reconstruct
    rep = reconstruct(in_dir, recon_dir, refine_normals=False)
    print(f"[recon] objects={rep['n_objects']} tris={rep['mesh_triangles']}")
    print(f"[done] verify with: python verify_isaac_sim.py {recon_dir/'physics_proxies.usda'}")


if __name__ == "__main__":
    main()

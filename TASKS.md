# BananaSim — Gemini Task Mode Prompts

Use these exact prompts in the Gemini App **Task Mode** after connecting this repository as a **Folder**.

---

## Task 1: Generate Nano Banana 3 Perception Maps

```text
You are operating in Task Mode. Use your image generation capabilities (Nano Banana 3) to create the required perception maps for `fixture/rgb.png` and save them directly into the `predicted/` directory of this repository. Create the directory if it does not exist. You MUST save them as lossless PNGs.

1. Generate a metric depth map of `fixture/rgb.png` using this continuous rainbow color gradient in meters: black at 0m, dark red at 0.38m, red at 0.80m, orange at 1.28m, yellow at 1.83m, yellow-green at 2.47m, green at 3.23m, aquamarine at 4.14m, cyan at 5.28m, sky blue at 6.73m, blue at 8.71m, violet at 11.6m, magenta at 16.5m, pink at 27.4m, pale pink at 50m, and white at infinity. Blend depth smoothly without original colors, textures, or shadows.
   -> Save to `predicted/depth_rgb.png`

2. Generate a camera-space 3D surface normal map aligned 1:1 with every pixel of `fixture/rgb.png` (+x right, +y up, +z toward viewer; R = (1 - nx)/2 * 255, G = (1 + ny)/2 * 255, B = (1 + nz)/2 * 255): camera-facing (+Z) is light blue (128, 128, 255), left-facing (-X) is pinkish red (255, 128, 128), right-facing (+X) is teal (0, 128, 128), upward-facing (+Y) is light green (128, 255, 128), downward-facing (-Y) is purple (128, 0, 128), tilted up+camera is pale cyan (128, 218, 218), tilted left+camera is orchid pink (218, 128, 218), and tilted right+camera is medium blue (37, 128, 218), blending smoothly across curves while stripping away all lighting, shadows, and textures.
   -> Save to `predicted/normals_rgb.png`

3. Generate an image of the segmentation mask of `fixture/rgb.png` where only the exact object(s) or region described as "wood-colored support slab" are filled with solid white and the rest of the image is filled with solid black.
   -> Save to `predicted/mask_1_rgb.png`

4. Generate an image of the segmentation mask of `fixture/rgb.png` where only the exact object(s) or region described as "blue rectangular block" are filled with solid white and the rest of the image is filled with solid black.
   -> Save to `predicted/mask_2_rgb.png`

5. Generate an image of the segmentation mask of `fixture/rgb.png` where only the exact object(s) or region described as "orange rectangular block" are filled with solid white and the rest of the image is filled with solid black.
   -> Save to `predicted/mask_3_rgb.png`
```

---

## Task 2: Decode and Reconstruct (Automated)

```text
You are operating in Task Mode. Run a Python script to decode the generated PNGs in `predicted/` using the pure-Numpy decoders in `google_perception.py`.

Steps:
1. Use `gp.decode_hilbert_depth()` to decode `predicted/depth_rgb.png` to `predicted/depth_m.npy` (target size 320x240).
2. Use `gp.decode_surface_normals()` to decode `predicted/normals_rgb.png` to `predicted/normals.npy` (target size 320x240).
3. Use `gp.decode_binary_mask()` to decode the 3 masks and combine them into `predicted/labels.npy` (assigning IDs 1, 2, 3).
4. Copy `fixture/camera.json` and `fixture/rgb.png` into `predicted/`.
```

Once these files exist, you can run the local reconstruction and Isaac Sim physics verification!

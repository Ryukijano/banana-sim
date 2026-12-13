# Extracted verbatim from Google Gemini Cookbook quickstarts/Promptable_visual_perception.ipynb (Apache-2.0)
# @title Load helpers, prompt templates, and decoders (hidden code)

import base64
from collections.abc import Sequence
import dataclasses
from io import BytesIO
import json
import math
from pathlib import Path
import os
import tempfile
import warnings
import textwrap
import time
from typing import Any
import urllib.error
import urllib.request

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps


def _clean_prompt(raw: str) -> str:
    """Collapse an indented multiline prompt into one clean paragraph."""
    return " ".join(textwrap.dedent(raw).split())

DOWNLOAD_TIMEOUT_SECONDS = 30
PROMPT_DISPLAY_WIDTH = 88
MAX_API_IMAGE_BYTES = 15 * 1024 * 1024
JPEG_FALLBACK_QUALITIES = (95, 92)
DEFAULT_MAX_RETRIES = 2
RETRY_BACKOFF_SECONDS = 1.5
_DEDUP_MIN_PIXELS = 4096
_PALETTE_CHUNK_SIZE = 131072

SAMPLE_IMAGE_BASE_URL = (
    "https://storage.googleapis.com/generativeai-downloads/"
    "images/visual_perception"
)
SAMPLE_CACHE_DIR = (
    Path(tempfile.gettempdir()) / "visual_perception_samples"
)
LOCAL_SAMPLE_DIRS = (
    Path("sample_images"),
    Path("images"),
    Path("/content/sample_images"),
)


def print_prompt(
    prompt: str,
    width: int = PROMPT_DISPLAY_WIDTH,
) -> None:
    """Print a prompt wrapped across readable lines."""
    print("Prompt:")
    for line in prompt.splitlines():
        if not line.strip():
            print()
        elif line.lstrip().startswith(("```", "{", "}")) or line.strip() in ("[", "]"):
            print(line)
        else:
            print(textwrap.fill(line, width=width))


def _to_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    """Normalize a PIL Image or NumPy array into an (H, W, 3) array."""
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"))
    arr = np.asarray(image)
    if arr.ndim == 2:
        return np.stack([arr] * 3, axis=-1)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return np.repeat(arr, 3, axis=-1)
    if arr.ndim == 3 and arr.shape[2] > 3:
        return arr[:, :, :3]
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(
            f"Expected 2D or 3D RGB image array, got shape {arr.shape}."
        )
    return arr


def _dedup_uint8_rgb(
    rgb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Deduplicate 24-bit uint8 RGB pixels via np.unique (> 4096 px)."""
    h, w = rgb.shape[:2]
    if rgb.dtype == np.uint8 and h * w > _DEDUP_MIN_PIXELS:
        flat_u8 = rgb.reshape(-1, 3)
        packed = (
            (flat_u8[:, 0].astype(np.uint32) << 16)
            | (flat_u8[:, 1].astype(np.uint32) << 8)
            | flat_u8[:, 2].astype(np.uint32)
        )
        uniq, inv = np.unique(packed, return_inverse=True)
        uniq_rgb = np.stack(
            [
                (uniq >> 16) & np.uint32(0xFF),
                (uniq >> 8) & np.uint32(0xFF),
                uniq & np.uint32(0xFF),
            ],
            axis=-1,
        )
        return uniq_rgb, inv.ravel()
    return rgb.reshape(-1, 3), None


def _open_clean_rgb(source: Path | BytesIO) -> Image.Image:
    """Open image, apply EXIF transpose, and strip ICC metadata."""
    with Image.open(source) as raw_img:
        transposed = ImageOps.exif_transpose(raw_img)
        rgb = transposed.convert("RGB")
    rgb.info.pop("icc_profile", None)
    return rgb.copy()


def load_sample_image(filename: str) -> Image.Image:
    """Load a curated sample image from local disk or GCS."""
    for local_dir in LOCAL_SAMPLE_DIRS:
        local_path = local_dir / filename
        if local_path.exists():
            return _open_clean_rgb(local_path)

    SAMPLE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached_path = SAMPLE_CACHE_DIR / filename
    if not cached_path.exists():
        url = f"{SAMPLE_IMAGE_BASE_URL}/{filename}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Gemini-Cookbook/1.0"},
        )
        tmp_path: Path | None = None
        try:
            with urllib.request.urlopen(
                req, timeout=DOWNLOAD_TIMEOUT_SECONDS
            ) as http_response:
                payload = http_response.read()
            if not payload:
                raise OSError("Empty response body.")
            with tempfile.NamedTemporaryFile(
                dir=SAMPLE_CACHE_DIR, delete=False
            ) as tmp_file:
                tmp_file.write(payload)
                tmp_path = Path(tmp_file.name)
            with Image.open(tmp_path) as check_img:
                check_img.verify()
            os.replace(tmp_path, cached_path)
            tmp_path = None
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            OSError,
        ) as exc:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Could not download '{filename}' from {url} ({exc}). "
                "Place the curated sample images in './sample_images/', "
                "or pass your own PIL Image directly to "
                "run_perception()."
            ) from exc
    return _open_clean_rgb(cached_path)


def encode_image_for_api(
    image: Image.Image,
    *,
    max_bytes: int = MAX_API_IMAGE_BYTES,
) -> dict[str, str]:
    """Serialize a PIL Image as a lossless base64 PNG dict for the API."""
    clean = ImageOps.exif_transpose(image).convert("RGB")
    buf = BytesIO()
    clean.save(buf, format="PNG")
    data = buf.getvalue()
    mime_type = "image/png"

    # Fall back to high-quality JPEG only if raw PNG exceeds API cap.
    if len(data) > max_bytes:
        for quality in JPEG_FALLBACK_QUALITIES:
            buf = BytesIO()
            clean.save(buf, format="JPEG", quality=quality)
            data = buf.getvalue()
            mime_type = "image/jpeg"
            if len(data) <= max_bytes:
                break

    return {
        "type": "image",
        "data": base64.b64encode(data).decode("utf-8"),
        "mime_type": mime_type,
    }


def run_perception(
    image: Image.Image,
    prompt: str,
    *,
    image_size: str = "1K",
    thinking_level: str = "medium",
    expect_text: bool = False,
    aspect_ratio: str | None = None,
    seed: int | None = None,
    extra_images: list[Image.Image] | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> dict[str, Any]:
    """Call the Interactions API for a single dense perception request."""
    eff_image_size = image_size
    eff_thinking_level: str | None = thinking_level

    is_flash_lite = "flash-lite-image" in MODEL_ID
    is_31_flash = "3.1-flash-image" in MODEL_ID or is_flash_lite
    is_3_pro = "3-pro-image" in MODEL_ID

    if is_31_flash and eff_thinking_level == "medium":
        eff_thinking_level = "high"
        print(
            f"[{MODEL_ID}] thinking_level='medium' is unsupported; "
            "using 'high'."
        )
    if is_3_pro and eff_thinking_level is not None:
        print(
            f"[{MODEL_ID}] thinking is always-on; omitting "
            f"thinking_level='{eff_thinking_level}'."
        )
        eff_thinking_level = None
    if is_flash_lite and eff_image_size != "1K":
        print(
            f"[{MODEL_ID}] image_size='{eff_image_size}' is "
            "unsupported; clamping to '1K'."
        )
        eff_image_size = "1K"

    input_blocks: list[dict[str, Any]] = [
        {"type": "text", "text": prompt},
        encode_image_for_api(image),
    ]
    for extra in extra_images or []:
        input_blocks.append(encode_image_for_api(extra))

    image_format: dict[str, Any] = {
        "type": "image",
        "image_size": eff_image_size,
    }
    # Request lossless PNG on Nano Banana 3 to avoid JPEG 4:2:0
    # artifacts on masks, depth, and surface normals.
    jpeg_only = (
        "nano-banana-2.1" in MODEL_ID
        or is_31_flash
        or is_3_pro
        or "2.5-flash-image" in MODEL_ID
    )
    if not jpeg_only:
        image_format["mime_type"] = "image/png"
    if aspect_ratio is not None:
        image_format["aspect_ratio"] = aspect_ratio

    response_format: Any = (
        [{"type": "text"}, image_format] if expect_text else image_format
    )
    generation_config: dict[str, Any] = {}
    if eff_thinking_level is not None:
        generation_config["thinking_level"] = eff_thinking_level
    if seed is not None:
        generation_config["seed"] = int(seed)

    create_kwargs: dict[str, Any] = {
        "model": MODEL_ID,
        "input": input_blocks,
        "response_format": response_format,
    }
    if generation_config:
        create_kwargs["generation_config"] = generation_config

    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        t0 = time.perf_counter()
        try:
            interaction = client.interactions.create(**create_kwargs)
        except Exception as exc:
            last_error = exc
            status_code = getattr(exc, "code", None)
            is_permanent_4xx = (
                isinstance(status_code, int)
                and 400 <= status_code < 500
                and status_code != 429
            )
            if attempt < max_retries and not is_permanent_4xx:
                time.sleep(RETRY_BACKOFF_SECONDS * (attempt + 1))
                continue
            raise

        elapsed = time.perf_counter() - t0
        text = (getattr(interaction, "output_text", None) or "").strip()
        abstained = "nothing to segment" in text.lower()
        out_img_obj = getattr(interaction, "output_image", None)

        if abstained:
            return {
                "image": None,
                "text": text,
                "abstained": True,
                "latency_s": elapsed,
                "interaction": interaction,
            }

        if out_img_obj is not None and getattr(out_img_obj, "data", None):
            raw_bytes = base64.b64decode(out_img_obj.data)
            with BytesIO(raw_bytes) as buf, Image.open(buf) as raw_img:
                out_pil = raw_img.convert("RGB")
            return {
                "image": out_pil,
                "text": text,
                "abstained": False,
                "latency_s": elapsed,
                "interaction": interaction,
            }

        # Retry transient empty-image turns up to max_retries.
        if attempt < max_retries:
            time.sleep(RETRY_BACKOFF_SECONDS * (attempt + 1))
            continue

        return {
            "image": None,
            "text": text,
            "abstained": False,
            "latency_s": elapsed,
            "interaction": interaction,
        }

    raise RuntimeError(f"Perception request failed: {last_error}")


RGB = tuple[int, int, int]

def format_english_list(items: Sequence[str]) -> str:
    """Format a sequence of strings as an English list with Oxford comma."""
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + ", and " + items[-1]


def generate_distinct_rgb_colors(k: int) -> list[RGB]:
    """Generate k maximally separated non-black RGB colors via grid FPS."""
    if k <= 0:
        return []
    s = 2
    while s**3 - 1 < k:
        s += 1
    vals = [int(round(i * 255.0 / (s - 1))) for i in range(s)]
    candidates = [
        (r, g, b)
        for r in vals
        for g in vals
        for b in vals
        if (r, g, b) != (0, 0, 0)
    ]
    if k >= len(candidates):
        candidates.sort(
            key=lambda c: (-(c[0] ** 2 + c[1] ** 2 + c[2] ** 2), c)
        )
        return candidates[:k]

    selected: list[RGB] = [(255, 0, 0)]
    min_dist: dict[RGB, float] = {}
    for c in candidates:
        if c == selected[0]:
            continue
        d_black = math.sqrt(c[0] ** 2 + c[1] ** 2 + c[2] ** 2)
        d_first = math.sqrt(
            sum((a - b) ** 2 for a, b in zip(c, selected[0]))
        )
        min_dist[c] = min(d_first, d_black)

    while len(selected) < k:
        best = max(
            min_dist,
            key=lambda c: (
                min_dist[c],
                c[0] ** 2 + c[1] ** 2 + c[2] ** 2,
                c,
            ),
        )
        selected.append(best)
        del min_dist[best]
        for c in min_dist:
            d = math.sqrt(
                sum((a - b) ** 2 for a, b in zip(c, best))
            )
            if d < min_dist[c]:
                min_dist[c] = d
    return selected


def _rgb_to_hex(rgb: RGB) -> str:
    """Format an (R, G, B) tuple as uppercase '#RRGGBB'."""
    return f"#{int(rgb[0]):02X}{int(rgb[1]):02X}{int(rgb[2]):02X}"


def _hex_to_rgb(hex_str: str) -> RGB:
    """Parse a '#RRGGBB' hex string into an (R, G, B) tuple."""
    clean = hex_str.strip().lstrip("#")
    if len(clean) != 6:
        raise ValueError(
            f"Expected 6-digit hex color '#RRGGBB', got {hex_str!r}."
        )
    return (
        int(clean[0:2], 16),
        int(clean[2:4], 16),
        int(clean[4:6], 16),
    )


def prompt_instance_seg(
    target_objects: str | Sequence[str],
    *,
    allow_abstention: bool = True,
) -> str:
    """Build an open-vocabulary instance segmentation prompt."""
    if isinstance(target_objects, str):
        target = target_objects.strip()
    else:
        cleaned = [x.strip() for x in target_objects if x.strip()]
        target = format_english_list(cleaned)
    if not target:
        raise ValueError("target_objects must not be empty.")
    base = (
        "Based on this image, generate an image of the corresponding "
        f'instance segmentation map, where each instance of "{target}" '
        "is segmented in a distinct color, and the rest of the pixels "
        "are solid black."
    )
    if allow_abstention:
        base += (
            f' If there is no instance of "{target}" visible in the '
            'image, just reply "Nothing to segment."'
        )
    return base


def prompt_semantic_seg(
    classes: str | Sequence[str],
    *,
    full_scene: bool = False,
    palette: Sequence[RGB] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Build a custom-palette semantic segmentation prompt and legend."""
    if isinstance(classes, str):
        class_list = [
            c.strip() for c in classes.split(",") if c.strip()
        ]
    else:
        class_list = [c.strip() for c in classes if c.strip()]
    if not class_list:
        raise ValueError("classes must contain at least one class name.")

    colors = (
        list(palette)
        if palette is not None
        else generate_distinct_rgb_colors(len(class_list))
    )
    if len(colors) < len(class_list):
        raise ValueError(
            f"palette has {len(colors)} colors, but "
            f"{len(class_list)} classes were requested."
        )
    legend = [
        {"label": name, "color": colors[i]}
        for i, name in enumerate(class_list)
    ]
    lines = [
        f"{item['label']}: RGB({item['color'][0]}, "
        f"{item['color'][1]}, {item['color'][2]})"
        for item in legend
    ]

    if full_scene:
        header = (
            "[TASK: SEMANTIC_SEGMENTATION] Generate a semantic "
            "segmentation map where each pixel is assigned one of the "
            "following RGB colors (do not use black (0, 0, 0) or any "
            "unlisted color):"
        )
    else:
        header = (
            "[TASK: SEMANTIC_SEGMENTATION] Generate a semantic "
            "segmentation map where each pixel is assigned one of the "
            "following RGB colors, and fill all other pixels with solid "
            "black RGB(0, 0, 0) (do not use any unlisted color):"
        )
        lines.append("segmentation background: RGB(0, 0, 0)")

    return header + "\n" + "\n".join(lines), legend


def prompt_referring_seg(description: str) -> str:
    """Build a binary referring expression segmentation prompt."""
    text = description.strip()
    return (
        "[TASK: REFERRING_SEGMENTATION] Generate an image of the "
        "segmentation mask where only the exact object(s) or region "
        f'described as "{text}" are filled with solid white and the '
        "rest of the image is filled with solid black."
    )


def prompt_reasoning_seg(
    query: str,
    *,
    is_question: bool | None = None,
) -> str:
    """Build a reasoning segmentation prompt (question or short phrase)."""
    text = query.strip()
    if is_question is None:
        is_question = text.endswith("?")
    if is_question:
        return (
            "[TASK: REFERRING_SEGMENTATION] Answer the question by "
            "generating an image of the segmentation mask where only "
            "the exact concrete visible object(s) or part(s) answering "
            f'"{text}" are filled with solid white and the rest of the '
            "image is filled with solid black. Look closely at small or "
            "subtle details so the exact answering object or part is "
            "cleanly highlighted."
        )
    return (
        "[TASK: REFERRING_SEGMENTATION] Generate an image of the "
        "segmentation mask where only the exact concrete visible "
        f'object(s) or part(s) described as "{text}" are filled with '
        "solid white and the rest of the image is filled with solid "
        "black. Look closely at small or subtle details so the exact "
        "matching object or part is cleanly highlighted."
    )


def prompt_color_json_seg(
    targets: Sequence[dict[str, Any]],
    *,
    bg_hex: str = "#000000",
) -> tuple[str, list[dict[str, Any]]]:
    """Build an interactive box/point Color JSON prompt and legend."""
    if not targets:
        raise ValueError("targets must contain at least one box or point.")
    missing = sum(1 for t in targets if "mask_hex_color" not in t)
    auto_colors = generate_distinct_rgb_colors(missing)
    auto_idx = 0

    spec_list: list[dict[str, Any]] = []
    legend: list[dict[str, Any]] = []
    for idx, target in enumerate(targets, start=1):
        item = dict(target)
        if "mask_hex_color" not in item:
            item["mask_hex_color"] = _rgb_to_hex(auto_colors[auto_idx])
            auto_idx += 1
        spec_list.append(item)

        if "label" in item:
            display_label = str(item["label"])
        elif "box_2d" in item:
            display_label = f"box_{idx}"
        elif "point" in item:
            display_label = f"point_{idx}"
        else:
            display_label = f"object_{idx}"

        entry: dict[str, Any] = {
            "label": display_label,
            "color": _hex_to_rgb(item["mask_hex_color"]),
        }
        for key in ("box_2d", "point"):
            if key in item:
                entry[key] = item[key]
        legend.append(entry)

    spec_list.append(
        {"label": "segmentation background", "mask_hex_color": bg_hex}
    )
    json_spec = "[\n  " + ",\n  ".join(json.dumps(s) for s in spec_list) + "\n]"
    bg_desc = (
        f"solid black ({bg_hex})"
        if bg_hex.strip().upper() == "#000000"
        else f"solid background color ({bg_hex})"
    )
    prompt = (
        "[TASK: INSTANCE_SEGMENTATION] Generate an image of the flat, "
        "solid-color segmentation mask for the objects listed below "
        "(coordinates are 0-1000 with y vertical 0=top and x horizontal "
        '0=left; "point": [y, x], "box_2d": [ymin, xmin, ymax, xmax]). '
        "Fill only the single target instance at each point or box with "
        "its exact solid mask_hex_color, and fill everything else with "
        f"{bg_desc}:\n```json\n{json_spec}\n```"
    )
    return prompt, legend


def _is_empty_mask(
    rgb: np.ndarray,
    bg_color: RGB = (0, 0, 0),
    tol: int = 10,
) -> bool:
    """Return True when the image is entirely solid background."""
    diff = np.abs(
        rgb.astype(np.int32) - np.array(bg_color, dtype=np.int32)
    )
    return bool(np.all(diff < tol))


def _align_and_resize_mask(
    mask_img: Image.Image | np.ndarray,
    target_size: tuple[int, int],
    *,
    mode: str = "palette",
) -> np.ndarray:
    """Resize mask image to target (H, W) with task-safe interpolation."""
    arr = _to_rgb_array(mask_img)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    target_h, target_w = int(target_size[0]), int(target_size[1])
    if arr.shape[0] == target_h and arr.shape[1] == target_w:
        return arr

    if mode == "binary":
        resample = Image.Resampling.BILINEAR
    elif mode == "instance":
        shrinking = (target_h * target_w) < (arr.shape[0] * arr.shape[1])
        resample = (
            Image.Resampling.BOX
            if shrinking
            else Image.Resampling.BILINEAR
        )
    elif mode == "palette":
        resample = Image.Resampling.NEAREST
    else:
        raise ValueError(f"Unknown mode: {mode!r}.")

    return np.asarray(
        Image.fromarray(arr).resize(
            (target_w, target_h), resample=resample
        ),
        dtype=np.uint8,
    )


def _erode_3x3_bool(mask: np.ndarray) -> np.ndarray:
    """Pure-NumPy 3x3 binary erosion (zero-padded border)."""
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    return (
        p[:-2, :-2]
        & p[:-2, 1:-1]
        & p[:-2, 2:]
        & p[1:-1, :-2]
        & p[1:-1, 1:-1]
        & p[1:-1, 2:]
        & p[2:, :-2]
        & p[2:, 1:-1]
        & p[2:, 2:]
    )


def _dilate_ellipse_bool(mask: np.ndarray, radius: int) -> np.ndarray:
    """Pure-NumPy elliptical dilation matching MORPH_ELLIPSE."""
    if radius <= 0:
        return mask.copy()
    h, w = mask.shape
    padded = np.pad(
        mask, radius, mode="constant", constant_values=False
    )
    out = np.zeros((h, w), dtype=bool)
    for dy in range(-radius, radius + 1):
        dx_max = int(
            math.floor(
                radius
                * math.sqrt(max(0.0, 1.0 - (dy / radius) ** 2))
                + 0.5
            )
        )
        row_slice = slice(radius + dy, radius + dy + h)
        for dx in range(-dx_max, dx_max + 1):
            out |= padded[row_slice, radius + dx : radius + dx + w]
    return out


def _speckle_filter_label_map(
    label_map: np.ndarray,
    min_neighbors: int = 3,
) -> np.ndarray:
    """Drop isolated pixels with fewer than min_neighbors same-ID 8-neighbors."""
    if min_neighbors <= 0:
        return label_map
    h, w = label_map.shape
    p = np.pad(label_map, 1, mode="edge")
    same = np.zeros((h, w), dtype=np.int16)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            same += (
                p[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
                == label_map
            )
    cleaned = label_map.copy()
    cleaned[(label_map > 0) & (same < min_neighbors)] = 0
    return cleaned


def decode_binary_mask(
    mask_img: Image.Image | np.ndarray,
    *,
    label: str = "object",
    fg_color: RGB | None = None,
    bg_color: RGB = (0, 0, 0),
    threshold: int = 127,
    min_area_frac: float = 0.0,
    target_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Decode a binary segmentation mask using strict > 127 thresholding."""
    if target_size is not None:
        rgb = _align_and_resize_mask(
            mask_img, target_size, mode="binary"
        )
    else:
        rgb = _to_rgb_array(mask_img)
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    h, w = rgb.shape[:2]
    if _is_empty_mask(rgb, bg_color=bg_color):
        return np.zeros((h, w), dtype=np.int32), []

    if fg_color is None and bg_color == (0, 0, 0):
        gray = np.mean(rgb, axis=-1).astype(np.uint8)
        fg = gray > threshold
        out_color: RGB = (255, 255, 255)
    else:
        fg_c = np.array(
            fg_color or (255, 255, 255), dtype=np.int32
        )
        bg_c = np.array(bg_color, dtype=np.int32)
        px = rgb.astype(np.int32)
        fg = np.sum((px - fg_c) ** 2, axis=-1) < np.sum(
            (px - bg_c) ** 2, axis=-1
        )
        out_color = (int(fg_c[0]), int(fg_c[1]), int(fg_c[2]))

    area = int(fg.sum())
    if area == 0 or area < int(min_area_frac * h * w):
        return np.zeros((h, w), dtype=np.int32), []

    return fg.astype(np.int32), [
        {
            "id": 1,
            "label": label,
            "color": out_color,
            "mask": fg,
            "area_px": area,
        }
    ]


def decode_palette_masks(
    mask_img: Image.Image | np.ndarray,
    legend: list[dict[str, Any]],
    *,
    bg_color: RGB | None = (0, 0, 0),
    max_color_dist: float | None = 140.0,
    speckle_min_neighbors: int = 1,
    min_area_frac: float = 1e-4,
    target_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Decode semantic or Color JSON masks via 3D RGB Voronoi matching."""
    if target_size is not None:
        rgb = _align_and_resize_mask(
            mask_img, target_size, mode="palette"
        )
    else:
        rgb = _to_rgb_array(mask_img)
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    entries = list(legend)
    h, w = rgb.shape[:2]
    if not entries:
        return np.zeros((h, w), dtype=np.int32), []
    if bg_color is not None and _is_empty_mask(
        rgb, bg_color=bg_color
    ):
        return np.zeros((h, w), dtype=np.int32), []

    if bg_color is not None:
        palette = np.array(
            [bg_color] + [e["color"] for e in entries],
            dtype=np.float32,
        )
        cls_offset = 0
    else:
        palette = np.array(
            [e["color"] for e in entries], dtype=np.float32
        )
        cls_offset = 1

    palette_sq = np.sum(palette**2, axis=1, keepdims=True).T
    pts_raw, inv = _dedup_uint8_rgb(rgb)
    pixels = pts_raw.astype(np.float32)
    num_pts = pixels.shape[0]
    closest_pts = np.empty((num_pts,), dtype=np.int32)
    max_d_sq = (
        float(max_color_dist * max_color_dist)
        if max_color_dist is not None
        else None
    )

    for start in range(0, num_pts, _PALETTE_CHUNK_SIZE):
        end = min(start + _PALETTE_CHUNK_SIZE, num_pts)
        px = pixels[start:end]
        dists_sq = (
            np.sum(px**2, axis=1, keepdims=True)
            - np.float32(2.0) * (px @ palette.T)
            + palette_sq
        )
        idx = np.argmin(dists_sq, axis=1).astype(np.int32)
        if max_d_sq is not None:
            min_d = dists_sq[np.arange(px.shape[0]), idx]
            idx = np.where(min_d <= max_d_sq, idx + cls_offset, 0)
        else:
            idx = idx + cls_offset
        closest_pts[start:end] = idx

    closest = closest_pts[inv] if inv is not None else closest_pts
    label_map = closest.reshape(h, w)
    if speckle_min_neighbors > 0:
        label_map = _speckle_filter_label_map(
            label_map, speckle_min_neighbors
        )

    min_px = (
        max(1, int(min_area_frac * h * w))
        if min_area_frac > 0
        else 1
    )
    segments: list[dict[str, Any]] = []
    out_map = np.zeros((h, w), dtype=np.int32)
    next_id = 1

    for idx, entry in enumerate(entries, start=1):
        cls_mask = label_map == idx
        area = int(cls_mask.sum())
        if area < min_px:
            continue
        seg: dict[str, Any] = {
            "id": next_id,
            "label": entry["label"],
            "color": entry["color"],
            "mask": cls_mask,
            "area_px": area,
        }
        for meta_k in ("box_2d", "point"):
            if meta_k in entry:
                seg[meta_k] = entry[meta_k]
        segments.append(seg)
        out_map[cls_mask] = next_id
        next_id += 1

    return out_map, segments


def decode_instance_masks(
    mask_img: Image.Image | np.ndarray,
    *,
    bg_color: RGB = (0, 0, 0),
    color_tol: float = 36.0,
    merge_tol: float = 22.0,
    merge_bbox_factor: float = 5.0,
    min_area_frac: float = 1e-4,
    band_diag_pct: float = 0.15,
    max_components: int = 1500,
    max_working_side: int | None = 512,
    target_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Decode multi-instance masks via 3-step core-BFS + Union-Find."""
    rgb_src = _to_rgb_array(mask_img)
    if rgb_src.dtype != np.uint8:
        rgb_src = np.clip(rgb_src, 0, 255).astype(np.uint8)
    src_h, src_w = rgb_src.shape[:2]
    if target_size is not None:
        orig_h, orig_w = int(target_size[0]), int(target_size[1])
    else:
        orig_h, orig_w = src_h, src_w

    if (
        orig_h < 3
        or orig_w < 3
        or _is_empty_mask(rgb_src, bg_color=bg_color)
    ):
        return np.zeros((orig_h, orig_w), dtype=np.int32), []

    if (
        max_working_side is not None
        and max(orig_h, orig_w) > max_working_side
    ):
        scale = max_working_side / float(max(orig_h, orig_w))
        wh = max(3, int(round(orig_h * scale)))
        ww = max(3, int(round(orig_w * scale)))
        work = _align_and_resize_mask(
            rgb_src, (wh, ww), mode="instance"
        )
    else:
        work = _align_and_resize_mask(
            rgb_src, (orig_h, orig_w), mode="instance"
        )
        wh, ww = orig_h, orig_w

    tol_sq_f = float(color_tol * color_tol)
    tol_sq_int = int(tol_sq_f)
    band = max(
        1,
        int(round((band_diag_pct / 100.0) * math.hypot(wh, ww))),
    )
    min_area = int(min_area_frac * wh * ww)
    min_px = min(max(20, min_area // 5), max(1, min_area))

    # Step 1: Vectorized BG mask + 3x3 core detection + 8-BFS.
    w_i32 = work.astype(np.int32)
    bg_arr = np.array(bg_color, dtype=np.int32)
    is_bg = np.sum((w_i32 - bg_arr) ** 2, axis=-1) <= tol_sq_int

    center = w_i32[1:-1, 1:-1]
    core = ~is_bg[1:-1, 1:-1]
    n8_rc = (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    )
    for dy, dx in n8_rc:
        nb = (
            slice(1 + dy, wh - 1 + dy),
            slice(1 + dx, ww - 1 + dx),
        )
        core &= ~is_bg[nb]
        core &= np.sum((w_i32[nb] - center) ** 2, axis=-1) <= tol_sq_f

    pw, ph = ww + 2, wh + 2
    labels_pad = np.full((ph, pw), -1, dtype=np.int32)
    labels_pad[0, :] = 0
    labels_pad[-1, :] = 0
    labels_pad[:, 0] = 0
    labels_pad[:, -1] = 0
    labels_pad[1:-1, 1:-1][is_bg] = 0
    lbl_list = labels_pad.ravel().tolist()

    img_pad = np.zeros((ph, pw, 3), dtype=np.int32)
    img_pad[1:-1, 1:-1] = w_i32
    r_list = img_pad[:, :, 0].ravel().tolist()
    g_list = img_pad[:, :, 1].ravel().tolist()
    b_list = img_pad[:, :, 2].ravel().tolist()

    core_rc = np.argwhere(core)
    core_flat = (
        (core_rc[:, 0] + 2) * pw + (core_rc[:, 1] + 2)
    ).tolist()
    nb_offs = (-pw - 1, -pw, -pw + 1, -1, 1, pw - 1, pw, pw + 1)

    cnt_list: list[int] = []
    rgb_sums: list[list[float]] = []
    boxes: list[list[int]] = []
    cur = 0

    for seed_idx in core_flat:
        if lbl_list[seed_idx] != -1:
            continue
        if (
            lbl_list[seed_idx - pw - 1] == 0
            or lbl_list[seed_idx - pw] == 0
            or lbl_list[seed_idx - pw + 1] == 0
            or lbl_list[seed_idx - 1] == 0
            or lbl_list[seed_idx + 1] == 0
            or lbl_list[seed_idx + pw - 1] == 0
            or lbl_list[seed_idx + pw] == 0
            or lbl_list[seed_idx + pw + 1] == 0
        ):
            continue

        sr = r_list[seed_idx]
        sg = g_list[seed_idx]
        sb = b_list[seed_idx]
        lbl = cur + 1
        lbl_list[seed_idx] = lbl
        queue = [seed_idx]
        head = 0
        r_sum = g_sum = b_sum = 0
        y0 = y1 = seed_idx // pw
        x0 = x1 = seed_idx - y0 * pw

        while head < len(queue):
            idx = queue[head]
            head += 1
            r_sum += r_list[idx]
            g_sum += g_list[idx]
            b_sum += b_list[idx]
            cr = idx // pw
            cc = idx - cr * pw
            if cr < y0:
                y0 = cr
            if cr > y1:
                y1 = cr
            if cc < x0:
                x0 = cc
            if cc > x1:
                x1 = cc
            for off in nb_offs:
                nidx = idx + off
                if lbl_list[nidx] == -1:
                    dr = r_list[nidx] - sr
                    dg = g_list[nidx] - sg
                    db = b_list[nidx] - sb
                    if dr * dr + dg * dg + db * db <= tol_sq_f:
                        lbl_list[nidx] = lbl
                        queue.append(nidx)

        n_px = len(queue)
        if n_px < min_px:
            for qidx in queue:
                lbl_list[qidx] = 0
        else:
            cnt_list.append(n_px)
            rgb_sums.append(
                [float(r_sum), float(g_sum), float(b_sum)]
            )
            boxes.append([y0 - 1, y1, x0 - 1, x1])
            cur += 1
            if cur > max_components:
                warnings.warn(
                    f"Exceeded max_components={max_components}; "
                    "returning empty instance list.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return np.zeros((orig_h, orig_w), dtype=np.int32), []

    m = len(cnt_list)
    if m == 0:
        return np.zeros((orig_h, orig_w), dtype=np.int32), []

    labels_w = np.array(lbl_list, dtype=np.int32).reshape(ph, pw)[
        1:-1, 1:-1
    ]
    labels_w[labels_w < 0] = 0

    # Step 2: Union-Find color/box merging + area/solidity filter.
    cnt = np.array(cnt_list, dtype=np.int64)
    rgb_arr = np.array(rgb_sums, dtype=np.float64)
    box = np.array(boxes, dtype=np.int32)
    means = rgb_arr / cnt[:, None]
    b_area = (box[:, 1] - box[:, 0]).astype(np.float64) * (
        box[:, 3] - box[:, 2]
    ).astype(np.float64)

    parent = list(range(m))

    def _find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    d2 = np.sum(
        (means[:, None, :] - means[None, :, :]) ** 2, axis=-1
    )
    merge_tol_sq = merge_tol * merge_tol
    for i, j in zip(*np.nonzero(np.triu(d2 <= merge_tol_sq, 1))):
        comb = float(
            max(box[i, 1], box[j, 1]) - min(box[i, 0], box[j, 0])
        ) * float(
            max(box[i, 3], box[j, 3]) - min(box[i, 2], box[j, 2])
        )
        if comb <= merge_bbox_factor * (b_area[i] + b_area[j]):
            ri, rj = _find(int(i)), _find(int(j))
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)

    _, g_idx = np.unique(
        [_find(i) for i in range(m)], return_inverse=True
    )
    g_idx = g_idx.ravel()
    ng = int(g_idx.max()) + 1
    g_cnt = np.bincount(g_idx, weights=cnt).astype(np.int64)
    g_means = (
        np.stack(
            [
                np.bincount(g_idx, weights=rgb_arr[:, c])
                for c in range(3)
            ],
            axis=-1,
        )
        / g_cnt[:, None]
    ).astype(np.float32)
    g_box = np.stack(
        [
            np.full(ng, wh, np.int32),
            np.zeros(ng, np.int32),
            np.full(ng, ww, np.int32),
            np.zeros(ng, np.int32),
        ],
        axis=-1,
    )
    np.minimum.at(g_box[:, 0], g_idx, box[:, 0])
    np.maximum.at(g_box[:, 1], g_idx, box[:, 1])
    np.minimum.at(g_box[:, 2], g_idx, box[:, 2])
    np.maximum.at(g_box[:, 3], g_idx, box[:, 3])

    valid = g_cnt >= min_area
    if not valid.any():
        valid = g_cnt * 4 >= (g_box[:, 1] - g_box[:, 0]) * (
            g_box[:, 3] - g_box[:, 2]
        )
    if not valid.any():
        return np.zeros((orig_h, orig_w), dtype=np.int32), []

    nf = int(valid.sum())
    remap = np.zeros(ng, dtype=np.int32)
    remap[valid] = np.arange(1, nf + 1, dtype=np.int32)
    labels_w = np.concatenate([[0], remap[g_idx]]).astype(np.int32)[
        labels_w
    ]
    bboxes = np.clip(
        g_box[valid] + np.array([-band, band, -band, band]),
        0,
        [wh, wh, ww, ww],
    )
    f_means = g_means[valid]

    # Step 3: Local nearest-color refinement within elliptical band.
    img_f = work.astype(np.float32)
    bg_f = np.array(bg_color, dtype=np.float32)
    best = np.sum((img_f - bg_f) ** 2, axis=-1)
    arg = np.zeros((wh, ww), dtype=np.int32)
    for idx_k, (by0, by1, bx0, bx1) in enumerate(bboxes):
        k = idx_k + 1
        mc = labels_w[by0:by1, bx0:bx1] == k
        dilated = _dilate_ellipse_bool(mc, band)
        d = np.sum(
            (img_f[by0:by1, bx0:bx1] - f_means[idx_k]) ** 2,
            axis=-1,
        )
        bsub = best[by0:by1, bx0:bx1]
        upd = dilated & (d < bsub)
        bsub[upd] = d[upd]
        arg[by0:by1, bx0:bx1][upd] = k

    if (wh, ww) != (orig_h, orig_w):
        arg = np.asarray(
            Image.fromarray(arg.astype(np.int32)).resize(
                (orig_w, orig_h), Image.Resampling.NEAREST
            ),
            dtype=np.int32,
        )

    instances: list[dict[str, Any]] = []
    for idx_k in range(nf):
        mask = arg == (idx_k + 1)
        area = int(mask.sum())
        if area == 0:
            continue
        instances.append(
            {
                "label": "",
                "color": (
                    int(round(float(f_means[idx_k, 0]))),
                    int(round(float(f_means[idx_k, 1]))),
                    int(round(float(f_means[idx_k, 2]))),
                ),
                "mask": mask,
                "area_px": area,
            }
        )
    instances.sort(key=lambda x: x["area_px"], reverse=True)
    final_map = np.zeros((orig_h, orig_w), dtype=np.int32)
    for new_id, inst in enumerate(instances, start=1):
        inst["id"] = new_id
        inst["label"] = f"instance_{new_id}"
        final_map[inst["mask"]] = new_id
    return final_map, instances


def _mask_bbox_xyxy(mask: np.ndarray) -> list[int]:
    """Tight bounding box [xmin, ymin, xmax, ymax] (exclusive max)."""
    ys = np.flatnonzero(np.any(mask, axis=1))
    xs = np.flatnonzero(np.any(mask, axis=0))
    if ys.size == 0 or xs.size == 0:
        raise ValueError("Cannot compute bounding box of empty mask.")
    return [int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1]


def _mask_interior_point_xy(mask: np.ndarray) -> tuple[int, int]:
    """Find a deep interior (x, y) point inside concave masks."""
    x0, y0, x1, y1 = _mask_bbox_xyxy(mask)
    sub = mask[y0:y1, x0:x1]
    bh, bw = sub.shape
    step = max(1, max(bh, bw) // 64)
    cur = sub[::step, ::step]
    while True:
        nxt = _erode_3x3_bool(cur)
        if not nxt.any():
            break
        cur = nxt
    ys, xs = np.nonzero(cur)
    if len(ys) == 0:
        ys, xs = np.nonzero(sub)
        return int(x0 + xs[len(xs) // 2]), int(y0 + ys[len(ys) // 2])
    cy, cx = cur.shape[0] / 2.0, cur.shape[1] / 2.0
    best = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
    py = min(y1 - 1, y0 + int(ys[best]) * step + step // 2)
    px = min(x1 - 1, x0 + int(xs[best]) * step + step // 2)
    if mask[py, px]:
        return px, py
    ys_f, xs_f = np.nonzero(sub)
    best_f = int(
        np.argmin((ys_f - bh / 2.0) ** 2 + (xs_f - bw / 2.0) ** 2)
    )
    return int(x0 + xs_f[best_f]), int(y0 + ys_f[best_f])


def build_segment_records(
    segments: list[dict[str, Any]],
    image_shape: tuple[int, int],
    *,
    include_rle: bool = False,
) -> list[dict[str, Any]]:
    """Enrich decoded segments with bboxes, area %, interior xy, and RLE."""
    h, w = int(image_shape[0]), int(image_shape[1])
    total = float(max(1, h * w))
    records: list[dict[str, Any]] = []
    for seg in segments:
        mask = np.asarray(seg["mask"], dtype=bool)
        area = int(mask.sum())
        if area == 0:
            continue
        x0, y0, x1, y1 = _mask_bbox_xyxy(mask)
        ix, iy = _mask_interior_point_xy(mask)
        rec: dict[str, Any] = {
            "id": int(seg["id"]),
            "label": str(seg["label"]),
            "color_rgb": [int(c) for c in seg["color"]],
            "color_hex": _rgb_to_hex(seg["color"]),
            "area_px": area,
            "area_frac": round(area / total, 6),
            "bbox_xyxy": [x0, y0, x1, y1],
            "bbox_yxyx_norm_1000": [
                int(round(1000 * y0 / h)),
                int(round(1000 * x0 / w)),
                int(round(1000 * y1 / h)),
                int(round(1000 * x1 / w)),
            ],
            "interior_xy": [ix, iy],
            "mask": mask,
        }
        if include_rle:
            rec["rle"] = _mask_to_rle_coco(mask)
        for meta_k in ("box_2d", "point"):
            if meta_k in seg:
                rec[meta_k] = seg[meta_k]
        records.append(rec)
    return records


def _mask_to_rle_coco(mask: np.ndarray) -> dict[str, Any]:
    """Encode a boolean mask to pure-Python COCO LEB128 RLE."""
    h, w = mask.shape
    flat = np.asarray(mask, dtype=bool).ravel(order="F")
    if flat.size == 0:
        return {"size": [int(h), int(w)], "counts": ""}
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate(([0], changes, [flat.size]))
    counts = np.diff(starts).tolist()
    if flat[0]:
        counts = [0] + counts

    chars: list[str] = []
    for i, x in enumerate(counts):
        val = x - counts[i - 2] if i > 2 else x
        more = True
        while more:
            c = val & 0x1F
            val >>= 5
            more = (val != -1) if (c & 0x10) else (val != 0)
            if more:
                c |= 0x20
            chars.append(chr(c + 48))
    return {"size": [int(h), int(w)], "counts": "".join(chars)}


def export_segments_json(
    records: list[dict[str, Any]],
    image_shape: tuple[int, int],
    *,
    indent: int = 2,
) -> str:
    """Serialize decoded segment metadata + COCO RLE to clean JSON."""
    h, w = int(image_shape[0]), int(image_shape[1])
    payload = {
        "image_size": {"height": h, "width": w},
        "num_segments": len(records),
        "segments": [
            {k: v for k, v in r.items() if k != "mask"}
            for r in records
        ],
    }
    return json.dumps(payload, indent=indent)


def _render_segmentation_overlay(
    orig_img: Image.Image | np.ndarray,
    records: list[dict[str, Any]],
    *,
    mask_alpha: float = 0.50,
    darken_bg: float = 0.85,
    contour_px: int = 0,
    draw_labels: bool = False,
) -> Image.Image:
    """Render an alpha-blended overlay with contours and label pills."""
    rgb_u8 = _to_rgb_array(orig_img)
    if rgb_u8.dtype != np.uint8:
        rgb_u8 = np.clip(rgb_u8, 0, 255).astype(np.uint8)
    pil_orig = Image.fromarray(rgb_u8)
    dark = np.asarray(
        ImageEnhance.Brightness(pil_orig).enhance(darken_bg),
        dtype=np.float32,
    )
    rgb_f = rgb_u8.astype(np.float32)
    canvas = dark.copy()

    for rec in records:
        mask = rec["mask"]
        col = np.array(rec["color_rgb"], dtype=np.float32)
        canvas[mask] = (
            (1.0 - mask_alpha) * rgb_f[mask] + mask_alpha * col
        )
        if contour_px > 0:
            eroded = mask
            for _ in range(contour_px):
                eroded = _erode_3x3_bool(eroded)
            border = mask & ~eroded
            canvas[border] = np.clip(
                0.7 * col + 0.3 * 255.0, 0.0, 255.0
            )

    out = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    if draw_labels and records:
        h, w = rgb_u8.shape[:2]
        draw = ImageDraw.Draw(out, "RGBA")
        font_size = max(14, int(min(h, w) * 0.022))
        try:
            font = ImageFont.load_default(size=font_size)
        except TypeError:
            font = ImageFont.load_default()
        px_pad = max(6, font_size // 3)
        py_pad = max(3, font_size // 5)
        corner_r = max(4, font_size // 4)
        for rec in records:
            ix, iy = rec["interior_xy"]
            raw_text = str(rec["label"])
            text = (
                raw_text[:21] + "..."
                if len(raw_text) > 24
                else raw_text
            )
            bbox = draw.textbbox((0, 0), text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            pill_w = tw + 2 * px_pad
            pill_h = th + 2 * py_pad
            x0 = min(max(0, ix - pill_w // 2), max(0, w - pill_w))
            y0 = min(max(0, iy - pill_h // 2), max(0, h - pill_h))
            x1 = min(w, x0 + pill_w)
            y1 = min(h, y0 + pill_h)
            draw.rounded_rectangle(
                [x0, y0, x1, y1],
                radius=corner_r,
                fill=(0, 0, 0, 195),
            )
            draw.text(
                (x0 + px_pad - bbox[0], y0 + py_pad - bbox[1]),
                text,
                fill=(255, 255, 255, 255),
                font=font,
            )
    return out


def plot_segmentation_report(
    orig_img: Image.Image | np.ndarray,
    raw_mask_img: Image.Image | np.ndarray,
    records: list[dict[str, Any]],
    *,
    title: str = "Segmentation Result",
    draw_labels: bool = False,
    contour_px: int = 0,
    max_legend_items: int = 24,
    figsize: tuple[float, float] = (18, 7.0),
) -> plt.Figure:
    """Plot Original | Raw Mask | Decoded Overlay + Legend."""
    overlay = _render_segmentation_overlay(
        orig_img,
        records,
        draw_labels=draw_labels,
        contour_px=contour_px,
    )
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=150)
    seg_word = "segment" if len(records) == 1 else "segments"
    panels = [
        (_to_rgb_array(orig_img), "Original Image"),
        (raw_mask_img, "Raw Generated Mask"),
        (overlay, f"Decoded Overlay ({len(records)} {seg_word})"),
    ]
    for ax, (panel_img, subtitle) in zip(axes, panels):
        ax.imshow(panel_img)
        ax.set_title(subtitle, fontsize=11)
        ax.axis("off")

    bottom_margin = 0.02
    if records:
        handles = [
            mpatches.Patch(
                facecolor=tuple(c / 255.0 for c in rec["color_rgb"]),
                edgecolor="black",
                linewidth=0.5,
                label=str(rec["label"]),
            )
            for rec in records[:max_legend_items]
        ]
        if len(records) > max_legend_items:
            handles.append(
                mpatches.Patch(
                    facecolor="none",
                    edgecolor="none",
                    label=f"... +{len(records) - max_legend_items} more",
                )
            )
        ncol = min(5, max(1, len(handles)))
        n_rows = math.ceil(len(handles) / float(ncol))
        bottom_margin = min(0.24, max(0.11, 0.04 + 0.042 * n_rows))
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=ncol,
            frameon=True,
            fontsize=9,
            bbox_to_anchor=(0.5, 0.01),
        )

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.97)
    fig.tight_layout(rect=[0.0, bottom_margin, 1.0, 0.92])
    return fig


DEPTH_PROMPTS = {
    "default_calibrated": _clean_prompt(
        """
            [TASK: MONOCULAR_METRIC_DEPTH] Produce a metric depth
            visualization for this image using strictly this continuous
            rainbow color gradient in meters (do not use any other
            colormap): black at 0m, dark red at 0.38m, red at 0.80m,
            orange at 1.28m, yellow at 1.83m, yellow-green at 2.47m,
            green at 3.23m, aquamarine at 4.14m, cyan at 5.28m, sky blue
            at 6.73m, blue at 8.71m, violet at 11.6m, magenta at 16.5m,
            pink at 27.4m, pale pink at 50m, and white at infinity. Along
            receding ground planes, start at the true physical distance
            of the bottom image border (~1m on close-ups, ~2m in rooms,
            ~5-7m cyan/sky blue in street scenes) and blend smoothly
            without original colors, textures, or shadows.
        """
    ),
    "scene_calibrated_strict": _clean_prompt(
        """
            [TASK: MONOCULAR_METRIC_DEPTH] Produce a pixel-aligned metric
            depth map registered 1:1 to this image, using a continuous
            rainbow color gradient for true distance in meters: black at
            0m, dark red at 0.38m, red at 0.80m, orange at 1.28m, yellow
            at 1.83m, yellow-green at 2.47m, green at 3.23m, aquamarine
            at 4.14m, cyan at 5.28m, sky blue at 6.73m, blue at 8.71m,
            violet at 11.6m, magenta at 16.5m, pink at 27.4m, pale pink
            at 50m, and white at infinity. Calibrate foreground ground
            distance to camera geometry (close-ups ~0.5-2m, indoor rooms
            ~1.5-8m, large halls ~2.5-20m, outdoor streets starting
            around ~5-7m cyan/sky blue at the bottom border and receding
            to 30-80m+ pale pink and white sky) with sharp silhouettes
            and smooth planar gradients, zero textures, original colors,
            or shadows.
        """
    ),
    "concise_rainbow": _clean_prompt(
        """
            Generate a metric depth map for this image, represented using
            the rainbow colormap (black at 0m, red, yellow, green, cyan,
            blue, magenta, and white at infinity), with smooth gradients
            and no original colors, textures, or shadows.
        """
    ),
    "natural_language_anti_shading": _clean_prompt(
        """
            Produce a metric depth visualization for this image, using a
            continuous rainbow color gradient to encode distance: 0.1m
            away is dark maroon, 0.3m is dark red, 0.5m is crimson, 1m
            is red-orange, 2.5m is yellow-green, 4.5m is aquamarine
            (green-cyan), 6m is sky blue, 10m is blue-violet, 14m is
            violet, 20m is pink-magenta, 30m is light pink, 40m is pale
            pink, 60m is very pale pink, and 100m or more is almost
            white, with colors blending smoothly between these points.
            Estimate distances in true metric units. No original colors,
            no shadows, just a clean computer-vision depth map
            represented using the rainbow colormap. All surfaces,
            textures and patterns are completely replaced by solid smooth
            RGB color gradients representing distance from the camera.
        """
    ),
    "far_scene_10x_500m": _clean_prompt(
        """
            [TASK: MONOCULAR_METRIC_DEPTH] Produce a metric depth
            visualization for this wide outdoor or aerial scene using
            strictly this continuous 10x-scaled rainbow color gradient in
            meters (do not use any other colormap): black at 0m, dark red
            at 3.8m, red at 8.0m, orange at 12.8m, yellow at 18.3m,
            yellow-green at 24.7m, green at 32.3m, aquamarine at 41.4m,
            cyan at 52.8m, sky blue at 67.3m, blue at 87.1m, violet at
            116m, magenta at 165m, pink at 274m, pale pink at 500m, and
            white at infinity. Blend smoothly across receding terrain and
            structures without original colors, textures, or shadows.
        """
    ),
}

DEPTH_PROMPT_SCALES = {
    "far_scene_10x_500m": 10.0,
}

DEPTH_STEERING_SUFFIXES = {
    "none": "",
    "glass_see_through": _clean_prompt(
        """
            In the case of transparent surfaces (e.g. glass, window),
            ignore them. Predict the depth of the scene visible through
            these transparent objects.
        """
    ),
    "glass_first_surface": _clean_prompt(
        """
            In the case of transparent surfaces (e.g. glass, window), you
            will predict the depth of the first surface, even if it is
            transparent.
        """
    ),
    "painting_flat": "Consider the painting as a flat surface.",
    "painting_3d_scene": _clean_prompt(
        """
            You will not consider the painting as a flat surface,
            estimate the depth of the scene represented in the painting.
        """
    ),
}


def build_depth_prompt(preset: str, steering: str = "none") -> str:
    """Combine a depth prompt preset with an optional steering suffix."""
    base = DEPTH_PROMPTS[preset]
    suffix = DEPTH_STEERING_SUFFIXES.get(steering, "")
    return f"{base} {suffix}".strip()


_HILBERT_COLOR_CONTROLS = np.array(
    [
        [0.0, 0.0, 0.0],  # Black (0.00 m)
        [1.0, 0.0, 0.0],  # Red (0.80 m)
        [1.0, 1.0, 0.0],  # Yellow (1.83 m)
        [0.0, 1.0, 0.0],  # Green (3.23 m)
        [0.0, 1.0, 1.0],  # Cyan (5.28 m)
        [0.0, 0.0, 1.0],  # Blue (8.71 m)
        [1.0, 0.0, 1.0],  # Magenta (16.46 m)
        [1.0, 1.0, 1.0],  # White (infinity)
    ],
    dtype=np.float32,
)
_HILBERT_CHUNK_SIZE = 65536


@dataclasses.dataclass(frozen=True)
class _HilbertSemicircleGeometry:
    """Precomputed 7-segment + 6-arc geometry for rounded Hilbert RGB."""

    radius: np.float32
    starts: np.ndarray
    seg_lens: np.ndarray
    seg_dirs: np.ndarray
    arc_centers: np.ndarray
    arc_u: np.ndarray
    arc_v: np.ndarray
    cum_seg_lens: np.ndarray
    cum_arc_lens: np.ndarray


def _build_hilbert_semicircle_geometry(
    corner_radius: float,
) -> _HilbertSemicircleGeometry:
    """Precompute 7 truncated segments and 6 C1 quarter-circle arcs."""
    if not 0.0 <= corner_radius <= 0.5:
        raise ValueError(
            f"corner_radius must be in [0.0, 0.5], got {corner_radius}."
        )
    radius = np.float32(corner_radius)
    controls = _HILBERT_COLOR_CONTROLS
    seg_unit_dirs = controls[1:] - controls[:-1]

    starts = controls[:-1].copy()
    ends = controls[1:].copy()
    starts[1:] += radius * seg_unit_dirs[1:]
    ends[:-1] -= radius * seg_unit_dirs[:-1]
    seg_vecs = ends - starts
    seg_lens = np.linalg.norm(seg_vecs, axis=-1).astype(np.float32)
    seg_dirs = np.zeros_like(seg_vecs)
    np.divide(
        seg_vecs,
        seg_lens[:, None],
        out=seg_dirs,
        where=seg_lens[:, None] > 0.0,
    )

    corners = controls[1:-1]
    dirs_in = seg_unit_dirs[:-1]
    dirs_out = seg_unit_dirs[1:]
    arc_u = -dirs_out
    arc_v = dirs_in
    arc_centers = corners - radius * dirs_in + radius * dirs_out

    piece_lens = np.empty((13,), dtype=np.float32)
    piece_lens[0] = seg_lens[0]
    piece_lens[1::2] = np.float32(2.0) * radius
    piece_lens[2::2] = seg_lens[1:]
    cum_lens = np.concatenate(
        [
            np.zeros((1,), dtype=np.float32),
            np.cumsum(piece_lens, dtype=np.float32)[:-1],
        ]
    )
    return _HilbertSemicircleGeometry(
        radius=radius,
        starts=starts,
        seg_lens=seg_lens,
        seg_dirs=seg_dirs,
        arc_centers=arc_centers,
        arc_u=arc_u,
        arc_v=arc_v,
        cum_seg_lens=cum_lens[0::2],
        cum_arc_lens=cum_lens[1::2],
    )


def _project_hilbert_semicircle_flat(
    flat_rgb: np.ndarray,
    geom: _HilbertSemicircleGeometry,
) -> tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) float32 RGB onto 7 segments and 6 corner arcs."""
    num_pixels = flat_rgb.shape[0]
    out_w = np.empty((num_pixels,), dtype=np.float32)
    out_dist = np.empty((num_pixels,), dtype=np.float32)
    if num_pixels == 0:
        return out_w, out_dist

    total_len = np.float32(7.0)
    half_pi = np.float32(np.pi / 2.0)
    two_pi = np.float32(2.0 * np.pi)
    three_half_pi = np.float32(1.5 * np.pi)

    for start_idx in range(0, num_pixels, _HILBERT_CHUNK_SIZE):
        end_idx = min(start_idx + _HILBERT_CHUNK_SIZE, num_pixels)
        chunk = flat_rgb[start_idx:end_idx]
        rgb_expand = chunk[:, None, :]

        t_seg = np.sum(
            (rgb_expand - geom.starts) * geom.seg_dirs, axis=-1
        )
        t_seg_clamped = np.clip(t_seg, np.float32(0.0), geom.seg_lens)
        proj_seg = (
            geom.starts + t_seg_clamped[..., None] * geom.seg_dirs
        )
        dist_seg = np.sum((rgb_expand - proj_seg) ** 2, axis=-1)

        delta = rgb_expand - geom.arc_centers
        u_coord = np.sum(delta * geom.arc_u, axis=-1)
        v_coord = np.sum(delta * geom.arc_v, axis=-1)

        theta = np.arctan2(v_coord, u_coord)
        dist_0 = np.minimum(np.abs(theta), np.abs(theta - two_pi))
        dist_pi2 = np.minimum(
            np.abs(theta - half_pi), np.abs(theta + three_half_pi)
        )
        is_inside = (theta >= 0.0) & (theta <= half_pi)
        best_theta = np.where(
            is_inside,
            theta,
            np.where(dist_0 < dist_pi2, np.float32(0.0), half_pi),
        )

        proj_u = geom.radius * np.cos(best_theta)
        proj_v = geom.radius * np.sin(best_theta)
        proj_arc = (
            geom.arc_centers
            + proj_u[..., None] * geom.arc_u
            + proj_v[..., None] * geom.arc_v
        )
        dist_arc = np.sum((rgb_expand - proj_arc) ** 2, axis=-1)

        w_seg = (geom.cum_seg_lens + t_seg_clamped) / total_len
        t_arc = geom.radius * (
            np.float32(1.0) + np.sin(best_theta) - np.cos(best_theta)
        )
        w_arc = (geom.cum_arc_lens + t_arc) / total_len

        all_dists = np.concatenate([dist_seg, dist_arc], axis=-1)
        all_ws = np.concatenate([w_seg, w_arc], axis=-1)
        min_idx = np.argmin(all_dists, axis=-1)
        row_idx = np.arange(chunk.shape[0])
        out_w[start_idx:end_idx] = np.clip(
            all_ws[row_idx, min_idx], np.float32(0.0), np.float32(1.0)
        )
        out_dist[start_idx:end_idx] = np.sqrt(
            np.maximum(all_dists[row_idx, min_idx], np.float32(0.0))
        )

    return out_w, out_dist


def _inverse_barron_power_transform(
    w_rel: np.ndarray,
    scale: float = 0.3,
    p: float = -3.0,
) -> np.ndarray:
    """Invert normalized Barron Power Transform w in [0, 1] to meters."""
    if scale <= 0.0:
        raise ValueError(f"scale must be positive, got {scale}.")
    if p >= -1.0:
        raise ValueError(
            f"p must be < -1.0 for asymptotic depth decoding, got {p}."
        )
    w_safe = np.clip(
        np.asarray(w_rel, dtype=np.float32),
        np.float32(0.0),
        np.nextafter(np.float32(1.0), np.float32(0.0)),
    )
    exponent = np.float32(1.0 / (p + 1.0))
    factor = np.float32(-p / scale)
    depth = factor * (
        (np.float32(1.0) - w_safe) ** exponent - np.float32(1.0)
    )
    return np.asarray(depth, dtype=np.float32)


def decode_hilbert_depth(
    rgb_img: Image.Image | np.ndarray,
    *,
    scale: float = 0.3,
    p: float = -3.0,
    depth_scale: float = 1.0,
    corner_radius: float = 10.0 / 255.0,
    clip_max_m: float | None = None,
    target_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode a rounded-corner Hilbert RGB depth image to metric depth."""
    if depth_scale <= 0.0:
        raise ValueError(
            f"depth_scale must be positive, got {depth_scale}."
        )
    geom = _build_hilbert_semicircle_geometry(corner_radius)
    rgb = _to_rgb_array(rgb_img)
    h, w = rgb.shape[:2]

    if target_size is not None:
        th, tw = int(target_size[0]), int(target_size[1])
        if th <= 0 or tw <= 0:
            raise ValueError(
                f"target_size must be positive, got {target_size}."
            )
        if th * tw < h * w:
            rgb_u8 = (
                rgb
                if rgb.dtype == np.uint8
                else np.clip(rgb, 0, 255).astype(np.uint8)
            )
            rgb = np.asarray(
                Image.fromarray(rgb_u8).resize(
                    (tw, th), Image.Resampling.NEAREST
                )
            )
            h, w = th, tw

    pts_raw, inv = _dedup_uint8_rgb(rgb)
    pts = pts_raw.astype(np.float32) / np.float32(255.0)

    w_uniq, dist_uniq = _project_hilbert_semicircle_flat(pts, geom)
    d_uniq = _inverse_barron_power_transform(
        w_uniq, scale=scale, p=p
    )
    if depth_scale != 1.0:
        d_uniq = (d_uniq * np.float32(depth_scale)).astype(np.float32)

    if inv is not None:
        w_map = w_uniq[inv].reshape(h, w)
        depth_m = d_uniq[inv].reshape(h, w)
        dist_map = dist_uniq[inv].reshape(h, w)
    else:
        w_map = w_uniq.reshape(h, w)
        depth_m = d_uniq.reshape(h, w)
        dist_map = dist_uniq.reshape(h, w)

    if clip_max_m is not None:
        depth_m = np.clip(
            depth_m, np.float32(0.0), np.float32(clip_max_m)
        )

    if target_size is not None and (h, w) != (
        int(target_size[0]),
        int(target_size[1]),
    ):
        th, tw = int(target_size[0]), int(target_size[1])
        depth_m = np.asarray(
            Image.fromarray(depth_m).resize(
                (tw, th), Image.Resampling.NEAREST
            ),
            dtype=np.float32,
        )
        w_map = np.asarray(
            Image.fromarray(w_map).resize(
                (tw, th), Image.Resampling.NEAREST
            ),
            dtype=np.float32,
        )
        dist_map = np.asarray(
            Image.fromarray(dist_map).resize(
                (tw, th), Image.Resampling.NEAREST
            ),
            dtype=np.float32,
        )

    return depth_m, w_map, dist_map


def plot_depth_report(
    orig_img: Image.Image | np.ndarray,
    raw_depth_img: Image.Image | np.ndarray,
    depth_m: np.ndarray,
    *,
    title: str = "Monocular Metric Depth Report",
    clip_max_m: float | None = None,
    probe_points_norm: list[tuple[float, float, str]] | None = None,
    figsize: tuple[float, float] = (18, 5.5),
) -> plt.Figure:
    """Plot Input | Raw Hilbert RGB | Decoded Metric Depth with probes."""
    orig_rgb = _to_rgb_array(orig_img)
    h, w = depth_m.shape
    vmax = (
        float(clip_max_m)
        if clip_max_m is not None
        else float(np.percentile(depth_m[np.isfinite(depth_m)], 95))
    )
    vmax = max(vmax, 1.0)

    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=150)
    axes[0].imshow(orig_rgb)
    axes[0].set_title("Original Image", fontsize=11)
    axes[0].axis("off")

    axes[1].imshow(raw_depth_img)
    axes[1].set_title("Color-Encoded Depth (Near -> Far)", fontsize=11)
    axes[1].axis("off")

    im = axes[2].imshow(
        np.clip(depth_m, 0.0, vmax),
        cmap="turbo",
        vmin=0.0,
        vmax=vmax,
    )
    axes[2].set_title(
        f"Decoded Metric Depth (0-{vmax:.1f} m)", fontsize=11
    )
    axes[2].axis("off")
    cbar_shrink = min(0.92, max(0.55, (h / float(w)) * 1.25))
    cbar = fig.colorbar(
        im,
        ax=axes[2],
        fraction=0.046,
        pad=0.04,
        shrink=cbar_shrink,
        aspect=20,
    )
    cbar.set_label("Distance (meters)")

    for fx_n, fy_n, label in probe_points_norm or []:
        px = int(round(fx_n * (w - 1)))
        py = int(round(fy_n * (h - 1)))
        val_m = float(depth_m[py, px])
        axes[2].scatter(
            [px],
            [py],
            s=55,
            c="white",
            edgecolors="black",
            linewidths=1.2,
        )
        dx, ha = (-12, "right") if px > 0.70 * w else (12, "left")
        dy, va = (12, "top") if py < 0.12 * h else (-12, "bottom")
        axes[2].text(
            px + dx,
            py + dy,
            f"{label}: {val_m:.2f} m",
            color="white",
            fontsize=9,
            fontweight="bold",
            ha=ha,
            va=va,
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "black",
                "alpha": 0.72,
            },
        )

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.97)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    return fig


NORMAL_PROMPTS = {
    "default_8_anchor": _clean_prompt(
        """
            Generate a camera-space 3D surface normal map aligned 1:1
            with every pixel of this image (+x right, +y up, +z toward
            viewer; R = (1 - nx)/2 * 255, G = (1 + ny)/2 * 255,
            B = (1 + nz)/2 * 255): camera-facing (+Z) is light blue
            (128, 128, 255), left-facing (-X) is pinkish red
            (255, 128, 128), right-facing (+X) is teal (0, 128, 128),
            upward-facing (+Y) is light green (128, 255, 128),
            downward-facing (-Y) is purple (128, 0, 128), tilted
            up+camera is pale cyan (128, 218, 218), tilted left+camera is
            orchid pink (218, 128, 218), and tilted right+camera is
            medium blue (37, 128, 218), blending smoothly across curves
            while stripping away all lighting, shadows, and textures.
        """
    ),
    "structural_9_anchor": _clean_prompt(
        """
            [TASK: SURFACE_NORMAL_ESTIMATION] Generate a camera-space 3D
            surface normal map aligned 1:1 with every pixel of this image
            (+x right, +y up, +z toward viewer; R = (1 - nx)/2 * 255,
            G = (1 + ny)/2 * 255, B = (1 + nz)/2 * 255): camera-facing
            (+Z) is light blue (128, 128, 255), left-facing (-X) is
            pinkish red (255, 128, 128), right-facing (+X) is teal
            (0, 128, 128), upward-facing (+Y) is light green
            (128, 255, 128), downward-facing (-Y) is purple
            (128, 0, 128), tilted up+camera is pale cyan (128, 218, 218),
            tilted down+camera is indigo-violet (128, 37, 218), tilted
            left+camera is orchid pink (218, 128, 218), and tilted
            right+camera is medium blue (37, 128, 218). Preserve flat
            planes, smooth curved surfaces, thin structures, and sharp
            orientation boundaries while stripping away all lighting,
            shadows, and textures.
        """
    ),
    "plain_natural_language": _clean_prompt(
        """
            Make an image that colors every pixel of this scene by the
            direction the visible surface faces, relative to the camera.
            A surface facing the camera is seen head-on, for example a
            wall directly ahead. Paint these surfaces light blue. A
            surface facing left is turned toward the left edge of the
            image, like the wall on the right side of a room. Paint these
            pinkish red. Surfaces facing right, like the left wall, are
            teal. Upward-facing surfaces such as floors and tabletops are
            light green. Downward-facing surfaces such as ceilings are
            purple. Tilted surfaces mix these colors. A floor seen at a
            slant, facing both up and toward the camera, is pale cyan. A
            right wall seen at an angle is orchid pink. A left wall seen
            at an angle is medium blue.
        """
    ),
    "anti_wall_drift": _clean_prompt(
        """
            [TASK: SURFACE_NORMAL_ESTIMATION] Generate a camera-space 3D
            surface normal map aligned 1:1 with every pixel of this image
            (+x right, +y up, +z toward viewer; R = (1 - nx)/2 * 255,
            G = (1 + ny)/2 * 255, B = (1 + nz)/2 * 255): camera-facing
            (+Z) is light blue (128, 128, 255), left-facing (-X) is
            pinkish red (255, 128, 128), right-facing (+X) is teal
            (0, 128, 128), upward-facing (+Y) is light green
            (128, 255, 128), downward-facing (-Y) is purple
            (128, 0, 128), tilted up+camera is pale cyan (128, 218, 218),
            tilted down+camera is indigo-violet (128, 37, 218), tilted
            left+camera is orchid pink (218, 128, 218), and tilted
            right+camera is medium blue (37, 128, 218). Surfaces facing
            directly toward the camera (+Z) must be solid, uniform light
            blue (128, 128, 255), not pink, purple, violet, or magenta.
            Strip away all lighting, shadows, and textures.
        """
    ),
    "concise_legend": _clean_prompt(
        """
            Generate a camera-relative surface normal map: light blue
            facing camera, pinkish-red facing left, teal facing right,
            light green facing up, purple facing down. Slanted surfaces
            interpolate smoothly. No textures, lighting, or shadows.
        """
    ),
}

NORMAL_STEERING_SUFFIXES = {
    "none": "",
    "mirror_first_surface": _clean_prompt(
        """
            In the case of reflective surfaces (e.g. mirror, water
            surface), you will predict the surface normals of the first
            surface, even if it is reflective.
        """
    ),
    "mirror_reflection": _clean_prompt(
        """
            In the case of reflections (e.g. through a mirror), you will
            not predict the surface normal of the mirror surface. You
            will instead estimate the surface normals of the object
            through the mirror.
        """
    ),
    "remove_occluder": _clean_prompt(
        """
            I want to visualize the surface normals as if the closest
            {occluder} to us had disappeared. Consider it transparent for
            this task. Predict the normals of the surfaces behind it.
        """
    ),
    "photo_depicted_3d": _clean_prompt(
        """
            Ignore the physical damage, cracks, creases, and flat paper
            surface of the photograph, and instead predict the surface
            normals of the 3D scene depicted inside the photograph.
        """
    ),
    "photo_physical_print": _clean_prompt(
        """
            Predict the surface normals of the physical surface of the
            photograph itself (a flat paper surface with the raised and
            recessed damaged cracks and creases), not the 3D scene
            depicted inside the photograph.
        """
    ),
}


def build_normal_prompt(
    preset: str,
    steering: str = "none",
    *,
    occluder: str = "object",
) -> str:
    """Combine a surface normal preset with an optional steering suffix."""
    base = NORMAL_PROMPTS[preset]
    suffix = NORMAL_STEERING_SUFFIXES.get(steering, "")
    if "{occluder}" in suffix:
        suffix = suffix.format(occluder=occluder)
    return f"{base} {suffix}".strip()


def decode_surface_normals(
    rgb_img: Image.Image | np.ndarray,
    *,
    convention: str = "opengl",
    target_size: tuple[int, int] | None = None,
    resize_method: str = "nearest",
    min_norm: float = 0.5,
    max_norm: float = 1.2,
    degenerate_threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Decode RGB surface normals into unit float32 vectors + diagnostics."""
    if convention not in ("opengl", "opencv", "raw"):
        raise ValueError(f"Unknown convention: {convention!r}.")
    if resize_method not in ("nearest", "bilinear"):
        raise ValueError(f"Unknown resize_method: {resize_method!r}.")

    rgb = _to_rgb_array(rgb_img)
    raw = (
        rgb.astype(np.float32) / np.float32(255.0) * np.float32(2.0)
        - np.float32(1.0)
    )
    raw_norm = np.linalg.norm(raw, axis=-1)
    valid_mask = (raw_norm >= min_norm) & (raw_norm <= max_norm)
    unit_norm_frac = float(
        np.mean(np.abs(raw_norm - np.float32(1.0)) < 0.2)
    )

    if target_size is not None:
        th, tw = int(target_size[0]), int(target_size[1])
        if th <= 0 or tw <= 0:
            raise ValueError(
                f"target_size must be positive, got {target_size}."
            )
        if raw.shape[:2] != (th, tw):
            resample = (
                Image.Resampling.NEAREST
                if resize_method == "nearest"
                else Image.Resampling.BILINEAR
            )
            raw = np.stack(
                [
                    np.asarray(
                        Image.fromarray(raw[..., c]).resize(
                            (tw, th), resample
                        ),
                        dtype=np.float32,
                    )
                    for c in range(3)
                ],
                axis=-1,
            )
            valid_mask = (
                np.asarray(
                    Image.fromarray(
                        valid_mask.astype(np.uint8) * 255
                    ).resize((tw, th), Image.Resampling.NEAREST)
                )
                > 127
            )

    norm = np.linalg.norm(raw, axis=-1, keepdims=True)
    safe_norm = np.where(norm < np.float32(1e-6), np.float32(1.0), norm)
    unit = (raw / safe_norm).astype(np.float32)

    if convention == "opengl":
        normals = np.stack(
            [-unit[..., 0], unit[..., 1], unit[..., 2]], axis=-1
        )
    elif convention == "opencv":
        normals = (-unit).astype(np.float32)
    else:
        normals = unit

    diagnostics = {
        "unit_norm_frac": unit_norm_frac,
        "valid_frac": float(np.mean(valid_mask)),
        "is_degenerate": unit_norm_frac < degenerate_threshold,
    }
    return normals, valid_mask, diagnostics


def relight_with_normals(
    normals_gl: np.ndarray,
    albedo_rgb: Image.Image | np.ndarray | None = None,
    *,
    light_dir_gl: tuple[float, float, float] = (0.6, 0.5, 0.6),
    light_color: tuple[float, float, float] = (1.0, 0.95, 0.85),
    ambient: float = 0.18,
    spec_strength: float = 0.25,
    shininess: float = 32.0,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Render Blinn-Phong virtual relighting from OpenGL unit normals."""
    n = np.asarray(normals_gl, dtype=np.float32)
    h, w = n.shape[:2]
    l_vec = np.asarray(light_dir_gl, dtype=np.float32)
    l_norm = float(np.linalg.norm(l_vec))
    if l_norm < 1e-8:
        raise ValueError("light_dir_gl must be non-zero.")
    l_vec = l_vec / np.float32(l_norm)

    view = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    half_vec = l_vec + view
    half_norm = float(np.linalg.norm(half_vec))

    diffuse = np.clip(
        np.sum(n * l_vec, axis=-1, keepdims=True), 0.0, 1.0
    )
    if half_norm < 1e-8:
        spec = np.float32(0.0)
    else:
        half_unit = half_vec / np.float32(half_norm)
        spec = (
            np.clip(
                np.sum(n * half_unit, axis=-1, keepdims=True),
                0.0,
                1.0,
            )
            ** np.float32(shininess)
        ) * np.float32(spec_strength)
    l_col = np.asarray(light_color, dtype=np.float32)
    irradiance = np.float32(ambient) + diffuse * l_col

    if albedo_rgb is not None:
        base_u8 = _to_rgb_array(albedo_rgb)
        if base_u8.dtype != np.uint8:
            base_u8 = np.clip(base_u8, 0, 255).astype(np.uint8)
        if base_u8.shape[:2] != (h, w):
            base_u8 = np.asarray(
                Image.fromarray(base_u8).resize(
                    (w, h), Image.Resampling.LANCZOS
                ),
                dtype=np.uint8,
            )
        base = base_u8.astype(np.float32) / np.float32(255.0)
        out = base * irradiance + spec
        if valid_mask is not None:
            out = np.where(valid_mask[..., None], out, base)
    else:
        out = irradiance + spec
        if valid_mask is not None:
            out = np.where(valid_mask[..., None], out, np.float32(0.0))

    return np.clip(out * np.float32(255.0), 0.0, 255.0).astype(
        np.uint8
    )


def plot_normals_report(
    orig_img: Image.Image | np.ndarray,
    raw_normals_img: Image.Image | np.ndarray,
    *,
    title: str = "Camera-Space 3D Surface Normals",
    figsize: tuple[float, float] = (12.5, 6.2),
) -> plt.Figure:
    """Plot Original | Surface Normals with a plain-English color key."""
    fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=150)
    axes[0].imshow(_to_rgb_array(orig_img))
    axes[0].set_title("Original Image", fontsize=11)
    axes[0].axis("off")

    axes[1].imshow(_to_rgb_array(raw_normals_img))
    axes[1].set_title("Camera-Space Surface Normals", fontsize=11)
    axes[1].axis("off")

    legend_items = [
        ((128 / 255.0, 128 / 255.0, 1.0), "Facing you (+Z)"),
        ((1.0, 128 / 255.0, 128 / 255.0), "Facing left (-X)"),
        ((0.0, 128 / 255.0, 128 / 255.0), "Facing right (+X)"),
        ((128 / 255.0, 1.0, 128 / 255.0), "Facing up (+Y)"),
        ((128 / 255.0, 0.0, 128 / 255.0), "Facing down (-Y)"),
    ]
    handles = [
        mpatches.Patch(
            facecolor=col, edgecolor="black", linewidth=0.5, label=lbl
        )
        for col, lbl in legend_items
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        frameon=True,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.97)
    fig.tight_layout(rect=[0.0, 0.10, 1.0, 0.92])
    return fig


print("Helpers, prompts, and decoders loaded.")
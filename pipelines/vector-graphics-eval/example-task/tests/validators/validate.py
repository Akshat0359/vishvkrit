#!/usr/bin/env python3
"""Deterministic inkscape-vector-construction verifier.

The verifier rasterizes /workspace/output.svg with rsvg-convert at the same
pixel size as /workspace/input.png, rejects SVGs that embed/link raster media,
and compares the rendered result to the visible reference with a weighted visual
metric:

    score =
          0.15 * SSIM
        + 0.10 * LPIPS_score
        + 0.15 * Edge IoU
        + 0.25 * Chamfer_score
        + 0.15 * Hausdorff_score
        + 0.10 * Color_similarity
        + 0.10 * RMSE_score

Every component is normalized so higher is better and a perfect match is 1.0:
LPIPS_score = 1 - LPIPS, RMSE_score = 1 - normalized_RMSE, and geometric
distances use exp(-distance / tau) after converting pixel distances to a
resolution-independent fraction of the image diagonal. SSIM and RMSE are
averaged only over the union foreground mask so the white background does not
leak similarity credit to a near-empty SVG.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

# --- Offline / determinism: must be set before torch / lpips import ----------
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HOME", "/opt/metrics/hf")
os.environ.setdefault("TORCH_HOME", "/opt/metrics/torch")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

WORKSPACE = Path("/workspace")
OUTPUT_SVG = WORKSPACE / "output.svg"
REFERENCE = WORKSPACE / "input.png"
JUDGE_ARTIFACTS = Path("/logs/artifacts/judge")

LPIPS_INPUT_SIZE = 256
CHAMFER_TAU = 0.015
HAUSDORFF_TAU = 0.060
EDGE_DILATION_ITERATIONS = 1
MAX_SVG_BYTES = 1_000_000
RENDER_TIMEOUT_SECONDS = 60

# Weights lean on the components that actually discriminate a real reconstruction
# from a near-empty SVG: the edge/chamfer/hausdorff geometry terms reward edges
# in the right places (real work), while SSIM and especially LPIPS hand free
# credit to any flat fill on the white background and so carry less weight.
WEIGHTS = {
    "ssim": 0.15,
    "lpips_score": 0.10,
    "edge_iou": 0.15,
    "chamfer_score": 0.25,
    "hausdorff_score": 0.15,
    "color_similarity": 0.10,
    "rmse_score": 0.10,
}

# Reject media embedding and active or external SVG content. Internal fragment
# references such as xlink:href="#gradient" remain valid vector constructs.
FORBIDDEN_ELEMENT_RE = re.compile(
    r"<\s*(?:script|foreignObject|image|feImage|iframe|object|embed)\b",
    re.IGNORECASE,
)
FORBIDDEN_DECLARATION_RE = re.compile(
    r"<!DOCTYPE\b|<!ENTITY\b|<\?xml-stylesheet\b",
    re.IGNORECASE,
)
EVENT_HANDLER_RE = re.compile(r"\bon[a-z0-9_-]+\s*=", re.IGNORECASE)
EXTERNAL_HREF_RE = re.compile(
    r"\b(?:href|xlink:href)\s*=\s*(['\"])\s*(?!#)[^'\"]+\1",
    re.IGNORECASE,
)
CSS_URL_RE = re.compile(r"url\(\s*([^)]+?)\s*\)", re.IGNORECASE)
STYLE_IMPORT_RE = re.compile(r"@import\b", re.IGNORECASE)
XML_BASE_RE = re.compile(r"\bxml:base\s*=", re.IGNORECASE)
VECTOR_ELEMENT_RE = re.compile(
    r"<\s*(?:path|rect|circle|ellipse|line|polyline|polygon|text|use)\b",
    re.IGNORECASE,
)

_LPIPS_MODEL = None


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def validate_svg_source(svg_text: str) -> list[str]:
    """Return safety/format problems without trying to render the SVG."""
    errors: list[str] = []
    if len(svg_text.encode("utf-8", errors="ignore")) > MAX_SVG_BYTES:
        errors.append(f"output.svg exceeds the {MAX_SVG_BYTES}-byte size limit")
    lowered = svg_text.casefold()
    if not svg_text.strip() or "<svg" not in lowered:
        errors.append("output.svg is missing an SVG root")
    if FORBIDDEN_DECLARATION_RE.search(svg_text):
        errors.append("DOCTYPE, ENTITY, and external stylesheet declarations are forbidden")
    if FORBIDDEN_ELEMENT_RE.search(svg_text):
        errors.append("embedded media, foreign HTML, and scripts are forbidden")
    if EVENT_HANDLER_RE.search(svg_text):
        errors.append("event-handler attributes are forbidden")
    if XML_BASE_RE.search(svg_text):
        errors.append("xml:base attributes are forbidden")
    if EXTERNAL_HREF_RE.search(svg_text):
        errors.append("non-fragment href references are forbidden")
    css_urls = [
        raw.strip().strip("\"'").strip()
        for raw in CSS_URL_RE.findall(svg_text)
    ]
    if STYLE_IMPORT_RE.search(svg_text) or any(
        not target.startswith("#") for target in css_urls
    ):
        errors.append("non-fragment CSS imports and URL references are forbidden")
    return errors


def get_lpips_model():
    """Load LPIPS once, on CPU, from the baked offline cache."""
    global _LPIPS_MODEL
    if _LPIPS_MODEL is None:
        import torch
        import lpips

        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.manual_seed(0)
        model = lpips.LPIPS(net="alex", verbose=False)
        model.eval()
        _LPIPS_MODEL = model.to("cpu")
    return _LPIPS_MODEL


def load_rgb(path: Path):
    from PIL import Image

    image = Image.open(path).convert("RGBA")
    background = Image.new("RGBA", image.size, (255, 255, 255, 255))
    background.alpha_composite(image)
    return background.convert("RGB")


def render_svg(svg_path: Path, reference_png: Path, rendered_png: Path) -> None:
    from PIL import Image

    reference = Image.open(reference_png)
    rendered_png.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "rsvg-convert",
            "-f",
            "png",
            "-w",
            str(reference.width),
            "-h",
            str(reference.height),
            "-o",
            str(rendered_png),
            str(svg_path),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=RENDER_TIMEOUT_SECONDS,
    )


def rgb_array(image) -> Any:
    import numpy as np

    return np.asarray(image, dtype=np.float32) / 255.0


def grayscale(rgb: Any) -> Any:
    import numpy as np

    return np.dot(rgb[..., :3], np.array([0.2126, 0.7152, 0.0722], dtype=np.float32))


def structural_similarity_score(reference_rgb: Any, rendered_rgb: Any) -> float:
    import numpy as np
    from skimage.metrics import structural_similarity

    # Average SSIM only over the union foreground mask so matching the (usually
    # large) white background does not leak similarity credit to a near-empty SVG.
    _, ssim_map = structural_similarity(
        reference_rgb, rendered_rgb, channel_axis=-1, data_range=1.0, full=True
    )
    per_pixel = ssim_map.mean(axis=-1)
    foreground = np.logical_or(foreground_mask(reference_rgb), foreground_mask(rendered_rgb))
    if not foreground.any():
        return 1.0
    return clamp01(float(per_pixel[foreground].mean()))


def lpips_similarity_score(reference_image, rendered_image) -> tuple[float, float]:
    import numpy as np
    import torch
    from PIL import Image

    model = get_lpips_model()

    def to_tensor(image):
        resized = image.resize((LPIPS_INPUT_SIZE, LPIPS_INPUT_SIZE), Image.Resampling.LANCZOS)
        arr = np.asarray(resized, dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to("cpu")

    with torch.no_grad():
        raw_distance = float(model(to_tensor(reference_image), to_tensor(rendered_image)).item())
    return clamp01(1.0 - raw_distance), raw_distance


def edge_mask(rgb: Any) -> Any:
    import numpy as np
    from scipy import ndimage as ndi

    gray = grayscale(rgb)
    dx = ndi.sobel(gray, axis=1, mode="nearest")
    dy = ndi.sobel(gray, axis=0, mode="nearest")
    magnitude = np.hypot(dx, dy)
    nonzero = magnitude[magnitude > 1e-6]
    if nonzero.size == 0:
        return np.zeros_like(gray, dtype=bool)
    threshold = max(0.025, float(np.percentile(nonzero, 70)) * 0.5)
    return magnitude >= threshold


def edge_iou_score(reference_edges: Any, rendered_edges: Any) -> float:
    import numpy as np
    from scipy import ndimage as ndi

    if not reference_edges.any() and not rendered_edges.any():
        return 1.0
    left = ndi.binary_dilation(reference_edges, iterations=EDGE_DILATION_ITERATIONS)
    right = ndi.binary_dilation(rendered_edges, iterations=EDGE_DILATION_ITERATIONS)
    union = np.logical_or(left, right).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(left, right).sum() / union)


def edge_distance_scores(reference_edges: Any, rendered_edges: Any) -> dict[str, float]:
    import numpy as np
    from scipy import ndimage as ndi

    height, width = reference_edges.shape
    image_diagonal = max(1.0, math.hypot(width, height))
    if not reference_edges.any() and not rendered_edges.any():
        chamfer_norm = 0.0
        hausdorff_norm = 0.0
    elif not reference_edges.any() or not rendered_edges.any():
        chamfer_norm = 1.0
        hausdorff_norm = 1.0
    else:
        dist_to_rendered = ndi.distance_transform_edt(~rendered_edges)
        dist_to_reference = ndi.distance_transform_edt(~reference_edges)
        reference_to_rendered = dist_to_rendered[reference_edges]
        rendered_to_reference = dist_to_reference[rendered_edges]
        chamfer_px = (float(reference_to_rendered.mean()) + float(rendered_to_reference.mean())) / 2.0
        hausdorff_px = max(float(reference_to_rendered.max()), float(rendered_to_reference.max()))
        chamfer_norm = chamfer_px / image_diagonal
        hausdorff_norm = hausdorff_px / image_diagonal

    return {
        "chamfer_distance": chamfer_norm,
        "hausdorff_distance": hausdorff_norm,
        "chamfer_score": math.exp(-chamfer_norm / CHAMFER_TAU),
        "hausdorff_score": math.exp(-hausdorff_norm / HAUSDORFF_TAU),
    }


def color_similarity_score(reference_rgb: Any, rendered_rgb: Any) -> float:
    import numpy as np

    reference_foreground = foreground_mask(reference_rgb)
    rendered_foreground = foreground_mask(rendered_rgb)
    foreground = np.logical_or(reference_foreground, rendered_foreground)
    if not foreground.any():
        return 1.0
    mean_abs_rgb_error = float(np.abs(reference_rgb[foreground] - rendered_rgb[foreground]).mean())
    return clamp01(1.0 - mean_abs_rgb_error)


def foreground_mask(rgb: Any) -> Any:
    import numpy as np

    white = np.ones(3, dtype=np.float32)
    return np.linalg.norm(rgb - white, axis=-1) > 0.04


def has_visible_content(rgb: Any) -> bool:
    mask = foreground_mask(rgb)
    min_pixels = max(4, int(mask.size * 0.0005))
    return bool(mask.sum() >= min_pixels)


def rmse_score(reference_rgb: Any, rendered_rgb: Any) -> tuple[float, float]:
    import numpy as np

    # Restrict RMSE to the union foreground mask for the same reason as SSIM:
    # the white background should not contribute free similarity.
    foreground = np.logical_or(foreground_mask(reference_rgb), foreground_mask(rendered_rgb))
    if not foreground.any():
        return 1.0, 0.0
    rmse = float(np.sqrt(np.mean((reference_rgb[foreground] - rendered_rgb[foreground]) ** 2)))
    return clamp01(1.0 - rmse), rmse


def weighted_score(scores: dict[str, float]) -> float:
    return sum(WEIGHTS[name] * scores[name] for name in WEIGHTS)


def image_similarity(checks: dict[str, bool], detail: dict[str, Any]) -> dict[str, float]:
    """Render output.svg, reject raster embedding, and compute weighted metrics."""
    checks["reference_exists"] = REFERENCE.is_file()
    checks["output_exists"] = OUTPUT_SVG.is_file()
    detail["formula"] = (
        "0.15*SSIM + 0.10*LPIPS_score + 0.15*Edge_IoU + "
        "0.25*Chamfer_score + 0.15*Hausdorff_score + "
        "0.10*Color_similarity + 0.10*RMSE_score"
    )
    detail["normalization"] = {
        "ssim": "mean SSIM over the union foreground mask only (white background excluded)",
        "lpips_score": "1 - LPIPS distance, clamped to [0, 1]",
        "rmse_score": "1 - RMSE over RGB values (union foreground mask only), normalized to [0, 1]",
        "chamfer_score": f"exp(-chamfer_distance / {CHAMFER_TAU}); distance is symmetric mean edge-to-edge pixels divided by image diagonal",
        "hausdorff_score": f"exp(-hausdorff_distance / {HAUSDORFF_TAU}); distance is symmetric max edge-to-edge pixels divided by image diagonal",
        "edge_iou": f"IoU of Sobel edge masks after {EDGE_DILATION_ITERATIONS}px binary dilation",
        "color_similarity": "1 - mean absolute RGB error over the union foreground mask",
    }
    detail["weights"] = WEIGHTS

    try:
        within_size_limit = (
            OUTPUT_SVG.is_file() and OUTPUT_SVG.stat().st_size <= MAX_SVG_BYTES
        )
        checks["output_within_size_limit"] = within_size_limit
        if not within_size_limit:
            raise RuntimeError(
                f"output.svg exceeds the {MAX_SVG_BYTES}-byte size limit"
            )
        svg_text = OUTPUT_SVG.read_text(errors="ignore") if OUTPUT_SVG.is_file() else ""
        valid_svg = bool(svg_text.strip()) and "<svg" in svg_text.lower()
        safety_errors = validate_svg_source(svg_text)
        vector_only = bool(VECTOR_ELEMENT_RE.search(svg_text))
        checks["output_valid_svg"] = valid_svg
        checks["output_safe_svg"] = not safety_errors
        checks["output_has_vector_content"] = vector_only
        if not valid_svg:
            raise RuntimeError("output.svg is missing or is not an SVG")
        if safety_errors:
            raise RuntimeError("; ".join(safety_errors))
        if not vector_only:
            raise RuntimeError("output.svg does not contain supported vector content")
        if not REFERENCE.is_file():
            raise RuntimeError("input.png reference does not exist")

        with tempfile.TemporaryDirectory(prefix="svg-render-") as tmp:
            rendered_png = Path(tmp) / "output.png"
            render_svg(OUTPUT_SVG, REFERENCE, rendered_png)
            checks["output_svg_readable"] = True
            reference_image = load_rgb(REFERENCE)
            rendered_image = load_rgb(rendered_png)
            checks["renders_at_reference_size"] = reference_image.size == rendered_image.size
            if not checks["renders_at_reference_size"]:
                raise RuntimeError(f"rendered size {rendered_image.size} != reference size {reference_image.size}")

            # Persist the exact composited images used by deterministic scoring.
            # These—not desktop screenshots—are the sole visual evidence sent
            # to the rubric judge.
            JUDGE_ARTIFACTS.mkdir(parents=True, exist_ok=True)
            reference_image.save(JUDGE_ARTIFACTS / "reference.png")
            rendered_image.save(JUDGE_ARTIFACTS / "candidate.png")

            reference_rgb = rgb_array(reference_image)
            rendered_rgb = rgb_array(rendered_image)
            checks["reference_has_visible_content"] = has_visible_content(reference_rgb)
            checks["rendered_has_visible_content"] = has_visible_content(rendered_rgb)
            if checks["reference_has_visible_content"] and not checks["rendered_has_visible_content"]:
                raise RuntimeError("rendered output appears blank against a nonblank reference")

            reference_edges = edge_mask(reference_rgb)
            rendered_edges = edge_mask(rendered_rgb)

            lpips_score, lpips_distance = lpips_similarity_score(reference_image, rendered_image)
            rmse_component, normalized_rmse = rmse_score(reference_rgb, rendered_rgb)
            distance_scores = edge_distance_scores(reference_edges, rendered_edges)
            scores = {
                "ssim": structural_similarity_score(reference_rgb, rendered_rgb),
                "lpips_score": lpips_score,
                "edge_iou": edge_iou_score(reference_edges, rendered_edges),
                "chamfer_score": clamp01(distance_scores["chamfer_score"]),
                "hausdorff_score": clamp01(distance_scores["hausdorff_score"]),
                "color_similarity": color_similarity_score(reference_rgb, rendered_rgb),
                "rmse_score": rmse_component,
            }
    except Exception as exc:
        detail["error"] = str(exc)
        checks.setdefault("output_svg_readable", False)
        checks.setdefault("renders_at_reference_size", False)
        return {name: 0.0 for name in WEIGHTS} | {"weighted_score": 0.0}

    checks["metrics_computed"] = True
    scores["weighted_score"] = weighted_score(scores)
    detail["lpips_distance"] = lpips_distance
    detail["normalized_rmse"] = normalized_rmse
    detail["chamfer_distance"] = distance_scores["chamfer_distance"]
    detail["hausdorff_distance"] = distance_scores["hausdorff_distance"]
    detail["reference_edge_pixels"] = int(reference_edges.sum())
    detail["rendered_edge_pixels"] = int(rendered_edges.sum())
    return scores


def main() -> int:
    checks: dict[str, bool] = {}
    detail: dict[str, Any] = {}
    scores = image_similarity(checks, detail)

    result = {
        "checks": checks,
        "failed_checks": [name for name, ok in checks.items() if not ok],
        "scores": scores,
        "detail": detail,
        "pass": all(checks.values()),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

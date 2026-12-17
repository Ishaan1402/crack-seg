"""Gradio demo Space for the crack-seg U-Net v3 on ZeroGPU."""

import logging
import os
import tempfile
import time

import cv2
import numpy as np
import torch

from src.config.schema import SystemSettings
from src.inference.sliding_window import SlidingWindowPredictor
from src.models.checkpoint import load_unet_checkpoint
from src.utils.device import select_device
from src.utils.visualizations import create_visual_overlay

# `spaces` is required on ZeroGPU but effect-free locally; `gradio` is only
# needed to build the UI. Both are optional imports so the app can be smoke
# tested on CPU without installing either.
try:
    import spaces
except ImportError:  # pragma: no cover - local CPU runs
    spaces = None

try:
    import gradio as gr
except ImportError:  # pragma: no cover - local CPU runs
    gr = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("crack_seg_space")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config", "config.yaml")
CHECKPOINT_PATH = os.path.join(BASE_DIR, "checkpoints", "unet_v3.pth")
HF_REPO_ID = "ishaan1402/crack-seg"
HF_FILENAME = "unet_v3.pth"

# Same side limit as the FastAPI service (8192 px). The service also caps the
# uploaded file at 50 MB; that is compressed size, so it is not a pixel limit.
MAX_IMAGE_DIM = 8192
MAX_PIXELS = MAX_IMAGE_DIM * MAX_IMAGE_DIM  # 67M px, so 8K UHD (33M) fits

settings = SystemSettings.load_from_yaml(CONFIG_PATH)
device = select_device()

if not os.path.exists(CHECKPOINT_PATH):
    logger.info("Downloading %s from %s ...", HF_FILENAME, HF_REPO_ID)
    os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
    from huggingface_hub import hf_hub_download
    hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=HF_FILENAME,
        local_dir=os.path.dirname(CHECKPOINT_PATH),
    )

model, detected_features = load_unet_checkpoint(CHECKPOINT_PATH, device)
predictor = SlidingWindowPredictor(model, settings, device)
logger.info(
    "Model ready: %s (features=%s, params=%.1fM, device=%s)",
    HF_FILENAME,
    detected_features,
    sum(p.numel() for p in model.parameters()) / 1e6,
    device,
)


def estimate_duration(image: np.ndarray) -> int:
    """Declare the ZeroGPU request duration from the expected patch count."""
    if image is None:
        return 10
    h, w = image.shape[:2]
    patch = predictor.patch_size
    stride = int(patch * (1.0 - settings.inference.overlap))

    def n_starts(size: int) -> int:
        if size <= patch:
            return 1
        starts = list(range(0, size - patch + 1, stride))
        if starts[-1] + patch < size:
            starts.append(size - patch)
        return len(starts)

    n_patches = n_starts(h) * n_starts(w)
    # Measured on ZeroGPU: ~0.0064 s per patch (8192x8192 = 1296 patches in
    # 8.3 s). ZeroGPU charges the requested time against the visitor's daily
    # quota, so ask for ~3x the measured rate instead of a large flat margin.
    return int(min(120, max(10, 5 + n_patches * 0.02)))


def _to_rgb(image: np.ndarray) -> np.ndarray:
    """Normalize any decoded Gradio input to an RGB uint8 array."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 1:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    return image


def _crack_stats(probs: np.ndarray, binary_mask: np.ndarray, elapsed_s: float) -> dict:
    """Derive inspection metrics from the probability map and binary mask."""
    area_pct = 100.0 * float(np.sum(binary_mask)) / binary_mask.size
    confidence = (
        float(probs[binary_mask == 1].mean()) if binary_mask.any() else 0.0
    )

    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary_mask, 8)
    regions = int(n_labels - 1)
    largest_px = int(stats[1:, cv2.CC_STAT_AREA].max()) if regions else 0
    largest_pct = 100.0 * largest_px / binary_mask.size if regions else 0.0

    cell = settings.metrics.density_cell_size
    max_d = settings.metrics.max_density_threshold
    h, w = binary_mask.shape
    grid_h, grid_w = int(np.ceil(h / cell)), int(np.ceil(w / cell))
    padded = cv2.copyMakeBorder(
        binary_mask, 0, grid_h * cell - h, 0, grid_w * cell - w,
        cv2.BORDER_CONSTANT, value=0,
    )
    grid = padded.reshape(grid_h, cell, grid_w, cell).mean(axis=(1, 3))
    max_density_pct = 100.0 * float(grid.max()) if grid.size else 0.0
    if max_density_pct >= 100.0 * max_d:
        risk = "HIGH"
    elif max_density_pct >= 50.0 * max_d:
        risk = "MODERATE"
    else:
        risk = "LOW"

    return {
        "area_pct": area_pct,
        "confidence": confidence,
        "regions": regions,
        "largest_pct": largest_pct,
        "max_density_pct": max_density_pct,
        "risk": risk,
        "inference_s": elapsed_s,
    }


def _stats_html(s: dict) -> str:
    """Risk banner + metric grid, styled to match the mockup (light/dark aware)."""
    risk = s["risk"]
    risk_class = {"HIGH": "risk-high", "MODERATE": "risk-moderate", "LOW": "risk-low"}[risk]
    risk_hint = {
        "HIGH": "Dense cracking in at least one area",
        "MODERATE": "Some locally dense cracking",
        "LOW": "Sparse or no cracking",
    }[risk]

    def cell(label: str, value: str, hint: str = "") -> str:
        hint_html = f'<div class="stat-hint">{hint}</div>' if hint else ""
        return (
            '<div class="stat-cell">'
            f'<div class="stat-label">{label}</div>'
            f'<div class="stat-value">{value}</div>'
            f"{hint_html}</div>"
        )

    return (
        '<div class="risk-banner">'
        '<div class="risk-cell">'
        '<div class="risk-label">Crack density level</div>'
        f'<div class="risk-value {risk_class}">{risk}</div>'
        f'<div class="risk-hint">{risk_hint}</div>'
        "</div>"
        '<div class="risk-cell">'
        '<div class="risk-label">Crack area</div>'
        '<div class="risk-value plain">'
        f"{s['area_pct']:.2f}%</div>"
        '<div class="risk-hint">of image area</div>'
        "</div>"
        "</div>"
        '<div class="stat-grid">'
        + cell("Detected regions", str(s["regions"]))
        + cell("Largest region", f"{s['largest_pct']:.1f}%", "of image area")
        + cell("Max local density", f"{s['max_density_pct']:.1f}%", "64 px cells")
        + cell("Mean confidence", f"{s['confidence']:.2f}")
        + cell("Inference time", f"{s['inference_s']:.1f}s", s.get("device", ""))
        + cell("Model", "U-Net v3", "7.9M params · sliding window")
        + "</div>"
    )


def _report_bar_html(report_path: str, width: int, height: int) -> str:
    """Caption bar attached under the report preview with a real download link."""
    from urllib.parse import quote

    href = f"/gradio_api/file={quote(report_path)}"
    return (
        '<div class="report-bar">'
        '<span class="file">crack_seg_report.png</span>'
        f'<span class="meta">PNG · {width} × {height}</span>'
        f'<a class="report-download" href="{href}" download="crack_seg_report.png">'
        "Download"
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">'
        '<path d="M12 3v12m0 0l-4-4m4 4l4-4M4 21h16"/></svg>'
        "</a>"
        "</div>"
    )


def _build_report(original_bgr, mask_bgr, heat_bgr, s: dict) -> np.ndarray:
    """Side-by-side inspection snapshot with a stats header and captions."""
    height = 420
    panels = []
    for img in (original_bgr, mask_bgr, heat_bgr):
        h, w = img.shape[:2]
        scale = height / h
        panels.append(cv2.resize(img, (int(w * scale), height), interpolation=cv2.INTER_AREA))

    width = sum(p.shape[1] for p in panels) + 4
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    x = 0
    for p in panels:
        canvas[:, x:x + p.shape[1]] = p
        x += p.shape[1] + 2

    header_h = 150
    header = np.full((header_h, width, 3), 255, dtype=np.uint8)
    lines = [
        "BRIDGE CRACK INSPECTION - U-Net v3",
        f"Crack area: {s['area_pct']:.2f}%    Density level: {s['risk']}",
        f"Regions: {s['regions']}    Largest: {s['largest_pct']:.1f}% of image    "
        f"Max local density: {s['max_density_pct']:.1f}%",
        f"Mean confidence: {s['confidence']:.2f}    Inference: {s['inference_s']:.1f} s",
    ]
    for i, line in enumerate(lines):
        color = (30, 40, 200) if i == 0 else (25, 25, 25)
        cv2.putText(header, line, (16, 34 + i * 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.68, color, 2, cv2.LINE_AA)

    cap_h = 40
    captions = np.full((cap_h, width, 3), 243, dtype=np.uint8)
    labels = ["ORIGINAL", "DETECTED CRACKS", "DENSITY HEATMAP"]
    x = 0
    for label, p in zip(labels, panels):
        tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0]
        cx = x + p.shape[1] // 2 - tw // 2
        cv2.putText(captions, label, (max(cx, 4), 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (70, 70, 70), 1, cv2.LINE_AA)
        x += p.shape[1] + 2

    return np.vstack([header, canvas, captions])


def _infer(image: np.ndarray):
    """GPU part only: sliding-window inference. Everything else runs on CPU."""
    t0 = time.perf_counter()
    probs, binary_mask, _ = predictor.predict_large_image(image)
    return probs, binary_mask, time.perf_counter() - t0


infer = spaces.GPU(duration=estimate_duration)(_infer) if spaces is not None else _infer


def _analyze(image: np.ndarray):
    """Validate, run inference on the GPU, then build the outputs on CPU."""
    if image is None:
        raise ValueError("Please upload an image.")
    image = _to_rgb(image)

    h, w = image.shape[:2]
    if max(h, w) > MAX_IMAGE_DIM:
        raise ValueError(
            f"Image is {max(h, w)} px on its longest side; the limit is {MAX_IMAGE_DIM} px."
        )
    if h * w > MAX_PIXELS:
        raise ValueError(
            f"Image has {h * w / 1e6:.0f}M pixels; the limit is {MAX_PIXELS / 1e6:.0f}M. Please downscale it."
        )

    probs, binary_mask, elapsed_s = infer(image)

    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    mask_bgr = create_visual_overlay(image_bgr, binary_mask, "mask", settings)
    heat_bgr = create_visual_overlay(image_bgr, binary_mask, "heatmap", settings)

    stats = _crack_stats(probs, binary_mask, elapsed_s)
    stats["device"] = {"cuda": "GPU (ZeroGPU)", "mps": "Apple GPU"}.get(device.type, "CPU")
    report_bgr = _build_report(image_bgr, mask_bgr, heat_bgr, stats)

    # Write into Gradio's upload/temp folder so /gradio_api/file= serves it.
    if gr is not None:
        report_dir = gr.utils.get_upload_folder()
        os.makedirs(report_dir, exist_ok=True)
    else:
        report_dir = None
    fd, report_path = tempfile.mkstemp(
        suffix=".png", prefix="crack_seg_report_", dir=report_dir
    )
    os.close(fd)
    cv2.imwrite(report_path, report_bgr)

    report_h, report_w = report_bgr.shape[:2]
    mask_only = cv2.cvtColor(
        (binary_mask * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB
    )
    return (
        cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB),
        mask_only,
        cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB),
        _stats_html(stats),
        cv2.cvtColor(report_bgr, cv2.COLOR_BGR2RGB),
        _report_bar_html(report_path, report_w, report_h),
    )


# Validation and output rendering stay outside the GPU call so they do not use
# the visitor's ZeroGPU quota.
analyze = _analyze

if gr is not None:
    # Gradio renders the Image placeholder as escaped text (no HTML), so keep
    # it as plain lines; the component shows its own native upload icon.
    UPLOAD_PLACEHOLDER = "Upload image\nJPEG · PNG · up to 8192 px"

    APP_CSS = """
    .gradio-container, .dark .gradio-container {
      max-width: 1080px !important;
      margin: 0 auto !important;
      --radius-xxs: 0px;
      --radius-xs: 0px;
      --radius-sm: 0px;
      --radius-md: 0px;
      --radius-lg: 0px;
      --radius-xl: 0px;
      --radius-xxl: 0px;
      --block-radius: 0px;
      --input-radius: 0px;
      --container-radius: 0px;
      --button-small-radius: 0px;
      --button-medium-radius: 0px;
      --button-large-radius: 0px;
      --checkbox-border-radius: 0px;
      --block-label-radius: 0px;
    }

    .gradio-container {
      background: var(--body-background-fill);
      --body-background-fill: #ffffff;
      --body-text-color: #171717;
      --body-text-color-subdued: #71717a;
      --block-background-fill: #ffffff;
      --block-border-color: #e4e4e7;
      --block-border-width: 1px;
      --block-shadow: none;
      --panel-background-fill: #ffffff;
      --panel-border-color: #e4e4e7;
      --input-background-fill: #ffffff;
      --input-background-fill-hover: #fafafa;
      --input-background-fill-focus: #ffffff;
      --input-border-color: #d4d4d8;
      --input-border-color-hover: #a1a1aa;
      --input-border-color-focus: #000000;
      --input-shadow: none;
      --input-shadow-focus: none;
      --button-border-width: 1px;
      --button-primary-background-fill: transparent;
      --button-primary-background-fill-hover: var(--body-text-color);
      --button-primary-border-color: var(--body-text-color);
      --button-primary-border-color-hover: var(--body-text-color);
      --button-primary-border-color-focus: var(--body-text-color);
      --button-primary-text-color: var(--body-text-color);
      --button-primary-text-color-hover: var(--body-background-fill);
      --button-primary-shadow: none;
      --button-primary-shadow-hover: none;
      --button-primary-shadow-focus: none;
      --button-primary-shadow-active: none;
      --button-small-padding: 6px 16px;
      --button-small-text-size: 12px;
      --button-small-text-weight: 600;
      --button-secondary-background-fill: #ffffff;
      --button-secondary-background-fill-hover: #f4f4f5;
      --button-secondary-border-color: #d4d4d8;
      --button-secondary-border-color-hover: #a1a1aa;
      --button-secondary-text-color: #171717;
      --button-secondary-text-color-hover: #171717;
      --link-text-color: #000000;
      --font-mono: "SF Mono", ui-monospace, "JetBrains Mono", Menlo, Consolas,
        monospace;
      --block-label-text-color: #52525b;
      --block-label-text-weight: 500;
      --prose-header-text-weight: 650;
      --prose-text-size: var(--text-md);
    }

    .dark .gradio-container {
      --body-background-fill: #000000;
      --body-text-color: #fafafa;
      --body-text-color-subdued: #a1a1aa;
      --block-background-fill: #000000;
      --block-border-color: #27272a;
      --panel-background-fill: #000000;
      --panel-border-color: #27272a;
      --input-background-fill: #0a0a0a;
      --input-background-fill-hover: #18181b;
      --input-background-fill-focus: #0a0a0a;
      --input-border-color: #3f3f46;
      --input-border-color-hover: #52525b;
      --input-border-color-focus: #fafafa;
      --button-secondary-background-fill: #000000;
      --button-secondary-background-fill-hover: #18181b;
      --button-secondary-border-color: #3f3f46;
      --button-secondary-border-color-hover: #52525b;
      --button-secondary-text-color: #fafafa;
      --button-secondary-text-color-hover: #fafafa;
      --link-text-color: #fafafa;
      --block-label-text-color: #a1a1aa;
    }

    #app-header h1 {
      font-size: 1.5rem !important;
      letter-spacing: -0.03em !important;
      font-weight: 650 !important;
      margin: 4px 0 20px !important;
      color: #0a0a0a !important;
    }

    .dark #app-header h1 {
      color: #fafafa !important;
    }

    #run-btn {
      display: flex !important;
      width: fit-content !important;
      justify-content: center !important;
      margin: 14px auto 0 !important;
      letter-spacing: 0.02em !important;
    }

    #result-tabs button[role="tab"] {
      border-radius: 0 !important;
      border: 1px solid var(--block-border-color) !important;
      background: transparent !important;
      font-weight: 500 !important;
      padding: 7px 18px !important;
      margin-right: -1px !important;
      color: var(--body-text-color-subdued) !important;
    }

    #result-tabs button[role="tab"][aria-selected="true"] {
      background: #0a0a0a !important;
      border-color: #0a0a0a !important;
      color: #ffffff !important;
    }

    .dark #result-tabs button[role="tab"][aria-selected="true"] {
      background: #fafafa !important;
      border-color: #fafafa !important;
      color: #000000 !important;
    }

    [data-testid="image"] {
      border-radius: 0 !important;
      border-style: solid !important;
    }

    [data-testid="image"] button {
      border-radius: 0 !important;
      border-style: solid !important;
    }

    .image-container {
      border-radius: 0 !important;
    }

    #stats-panel {
      margin-top: 26px !important;
    }

    /* risk banner + stat grid */
    .risk-banner {
      display: flex;
      border: 1px solid var(--block-border-color);
      background: var(--panel-background-fill);
    }
    .risk-cell {
      flex: 1;
      padding: 16px 20px;
    }
    .risk-cell + .risk-cell {
      border-left: 1px solid var(--block-border-color);
    }
    .risk-label {
      font-size: 10px;
      font-weight: 600;
      letter-spacing: 0.12em;
      text-transform: uppercase;
      color: var(--body-text-color-subdued);
      margin-bottom: 6px;
    }
    .risk-value {
      font-size: 24px;
      font-weight: 700;
      letter-spacing: 0.04em;
      color: var(--risk, var(--body-text-color));
      border-left: 3px solid var(--risk, var(--body-text-color));
      padding-left: 11px;
      line-height: 1.1;
    }
    .risk-value.plain {
      border-left: 0;
      padding-left: 0;
      font-family: var(--font-mono);
      font-size: 24px;
      font-weight: 600;
      letter-spacing: -0.02em;
      font-variant-numeric: tabular-nums;
      color: var(--body-text-color);
    }
    .risk-hint {
      margin-top: 6px;
      font-size: 11.5px;
      color: var(--body-text-color-subdued);
    }
    .risk-high { --risk: #dc2626; }
    .risk-moderate { --risk: #d97706; }
    .risk-low { --risk: #16a34a; }
    .dark .risk-high { --risk: #f87171; }
    .dark .risk-moderate { --risk: #fbbf24; }
    .dark .risk-low { --risk: #4ade80; }
    .stat-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      column-gap: 32px;
      background: var(--panel-background-fill);
      border: 1px solid var(--block-border-color);
      border-top: 0;
      padding: 0 20px;
    }
    .stat-cell {
      padding: 13px 0 14px;
      border-bottom: 1px solid var(--block-border-color);
    }
    .stat-cell:nth-last-child(-n+2) {
      border-bottom: 0;
    }
    .stat-label {
      font-size: 10px;
      font-weight: 600;
      letter-spacing: 0.12em;
      text-transform: uppercase;
      color: var(--body-text-color-subdued);
      margin-bottom: 5px;
    }
    .stat-value {
      font-family: var(--font-mono);
      font-size: 20px;
      font-weight: 600;
      letter-spacing: -0.02em;
      font-variant-numeric: tabular-nums;
      color: var(--body-text-color);
    }
    .stat-hint {
      margin-top: 4px;
      font-size: 11.5px;
      color: var(--body-text-color-subdued);
    }

    /* report preview + attached download bar */
    #report-col {
      gap: 0 !important;
    }
    #report-bar {
      margin-top: -1px;
    }
    .report-bar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      border: 1px solid var(--block-border-color);
      border-top: 0;
      padding: 9px 14px;
      background: var(--panel-background-fill);
    }
    .report-bar .file {
      font-family: var(--font-mono);
      font-size: 12px;
      color: var(--body-text-color-subdued);
    }
    .report-bar .meta {
      font-size: 10.5px;
      font-weight: 600;
      letter-spacing: 0.09em;
      text-transform: uppercase;
      color: var(--body-text-color-subdued);
    }
    .report-download {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 6px 14px;
      border: 1px solid var(--body-text-color);
      color: var(--body-text-color);
      background: transparent;
      font-size: 12px;
      font-weight: 600;
      letter-spacing: 0.02em;
      text-decoration: none;
      cursor: pointer;
      transition: background 120ms ease, color 120ms ease;
    }
    .report-download:hover {
      background: var(--body-text-color);
      color: var(--body-background-fill);
    }
    .report-download svg {
      width: 12px;
      height: 12px;
    }

    #footer-note {
      color: var(--body-text-color-subdued) !important;
      font-size: var(--text-sm) !important;
      border-top: 1px solid var(--block-border-color) !important;
      padding-top: 14px !important;
      margin-top: 22px !important;
    }
    """

    THEME = gr.themes.Base(
        primary_hue=gr.themes.colors.gray,
        secondary_hue=gr.themes.colors.gray,
        neutral_hue=gr.themes.colors.gray,
        font=["ui-sans-serif", "system-ui", "-apple-system", "Segoe UI", "Roboto", "sans-serif"],
        spacing_size=gr.themes.sizes.spacing_md,
    )

    with gr.Blocks(title="crack-seg v3 demo", theme=THEME, css=APP_CSS) as demo:
        gr.Markdown("# crack-seg v3 demo", elem_id="app-header")

        image_in = gr.Image(
            type="numpy",
            label="Bridge photo (JPEG/PNG)",
            sources=["upload"],
            height=360,
            placeholder=UPLOAD_PLACEHOLDER,
        )
        run_btn = gr.Button(
            "Run inspection \u25b8",
            variant="primary",
            size="sm",
            elem_id="run-btn",
        )

        with gr.Tabs(elem_id="result-tabs"):
            with gr.Tab("Detected cracks"):
                mask_out = gr.Image(label="Detected cracks", height=420)
            with gr.Tab("Mask"):
                mask_raw_out = gr.Image(label="Crack mask", height=420)
            with gr.Tab("Density heatmap"):
                heat_out = gr.Image(label="Density heatmap", height=420)
        stats_out = gr.HTML(elem_id="stats-panel", padding=False)
        with gr.Column(elem_id="report-col"):
            report_img = gr.Image(height=320)
            report_bar = gr.HTML(elem_id="report-bar", padding=False)

        outputs = [mask_out, mask_raw_out, heat_out, stats_out, report_img, report_bar]
        run_btn.click(fn=analyze, inputs=image_in, outputs=outputs)
        gr.Examples(
            examples=[
                ["examples/example_1.jpeg"],
                ["examples/example_2.jpg"],
                ["examples/example_3.jpg"],
            ],
            inputs=image_in,
            outputs=outputs,
            fn=analyze,
            label="Or try an example",
        )

        gr.Markdown(
            "**Notes:** images up to 8192 px per side, so 4K and 8K photos work. "
            "This Space runs on free ZeroGPU hardware, so daily GPU time is shared "
            "(about 5 minutes/day for logged-in free accounts, 2 minutes for anonymous "
            "visitors). Model: [ishaan1402/crack-seg](https://huggingface.co/ishaan1402/crack-seg) · "
            "Code: [Ishaan1402/crack-seg](https://github.com/Ishaan1402/crack-seg)",
            elem_id="footer-note",
        )
else:
    demo = None


if __name__ == "__main__":
    if demo is None:
        raise RuntimeError("gradio is not installed; install requirements.txt to launch the UI.")
    demo.launch()

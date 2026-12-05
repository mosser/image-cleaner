"""Single-page cleaning: keep the recto ink, drop the verso show-through."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage
from skimage.filters import threshold_multiotsu

from .config import Settings


@dataclass
class Result:
    """Output of cleaning one page."""

    image: np.ndarray  # grayscale uint8, recto ink on white
    metrics: dict = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    debug: np.ndarray | None = None  # BGR uint8 panel, only when asked


def estimate_background(gray: np.ndarray, window: int) -> np.ndarray:
    """Paper colour at each pixel: a local maximum filter erases the ink,
    a median filter smooths the result. Computed at reduced scale."""
    h, w = gray.shape
    scale = max(1, window // 8)
    small = cv2.resize(gray, (max(1, w // scale), max(1, h // scale)), interpolation=cv2.INTER_AREA)
    k = max(3, (window // scale) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    paper = cv2.dilate(small, kernel)
    paper = cv2.medianBlur(paper, k if k <= 255 else 255)
    return cv2.resize(paper, (w, h), interpolation=cv2.INTER_LINEAR)


def darkness_map(gray: np.ndarray, settings: Settings) -> tuple[np.ndarray, np.ndarray]:
    """Return (normalised gray in [0, 1] with paper at 1, darkness = 1 - it)."""
    window = max(9, round(settings.background_window * min(gray.shape)))
    paper = estimate_background(gray, window).astype(np.float32)
    normalised = np.clip(gray.astype(np.float32) / np.maximum(paper, 1.0), 0.0, 1.0)
    return normalised, 1.0 - normalised


def page_thresholds(darkness: np.ndarray, settings: Settings) -> tuple[float, float, float]:
    """Three-class Otsu split into paper / show-through / ink.
    Returns (low, high, separation)."""
    sample = darkness[::2, ::2].ravel()
    try:
        t1, t2 = threshold_multiotsu(sample, classes=3, nbins=256)
    except ValueError:  # flat image: a single grey level
        t1 = t2 = 1.0
    high = max(float(t2), settings.min_strong_darkness)
    low = float(t1) + settings.low_ratio * (float(t2) - float(t1))
    low = min(low, high)
    return low, high, float(t2) - float(t1)


def grow(seeds: np.ndarray, allowed: np.ndarray, radius: int) -> np.ndarray:
    """Geodesic dilation: grow seeds inside `allowed`, at most `radius` steps."""
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    current = seeds & allowed
    for _ in range(radius):
        grown = cv2.dilate(current.view(np.uint8), kernel).astype(bool) & allowed
        if np.array_equal(grown, current):
            break
        current = grown
    return current


def rust_mask(bgr: np.ndarray, settings: Settings) -> tuple[np.ndarray, int]:
    """Pixels of rust stains, and how many rust areas. See `Settings` for the rule."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = lab[..., 1] - 128.0, lab[..., 2] - 128.0
    hue = np.degrees(np.arctan2(b, a))
    reddish = (a >= settings.rust_region_redness) & (hue >= 0) & (hue <= settings.rust_hue_max)
    count, labels = cv2.connectedComponents(reddish.view(np.uint8), connectivity=8)
    if count <= 1:
        return np.zeros(reddish.shape, dtype=bool), 0
    median = np.asarray(ndimage.median(a, labels, index=np.arange(1, count)))
    is_rust = np.zeros(count, dtype=bool)
    is_rust[1:] = median >= settings.rust_min_redness
    return is_rust[labels], int(is_rust.sum())


def ruled_lines(mask: np.ndarray, settings: Settings) -> np.ndarray:
    """Pixels of long, thin horizontal runs that no thicker stroke covers."""
    t = settings.ruled_line_max_thickness
    vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (1, t + 1))
    thick = cv2.morphologyEx(mask.view(np.uint8), cv2.MORPH_OPEN, vertical).astype(bool)
    length = max(15, round(settings.ruled_line_min_length * mask.shape[1]))
    horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1))
    thin = (mask & ~thick).view(np.uint8)
    return cv2.morphologyEx(thin, cv2.MORPH_OPEN, horizontal).astype(bool)


def drop_specks(mask: np.ndarray, settings: Settings) -> tuple[np.ndarray, int]:
    """Remove connected components smaller than the minimum area."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.view(np.uint8), connectivity=8)
    if count <= 1:
        return mask, 0
    drop = stats[:, cv2.CC_STAT_AREA] < settings.min_component_area
    drop[0] = False
    return mask & ~drop[labels], int(drop.sum())


def clean(bgr: np.ndarray, settings: Settings, debug: bool = False) -> Result:
    """Clean one page given as a BGR uint8 image."""
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    normalised, darkness = darkness_map(gray, settings)
    low, high, separation = page_thresholds(darkness, settings)

    strong = darkness >= high
    weak = darkness >= low
    kept = grow(strong, weak, settings.growth_radius)

    lines = np.zeros_like(kept)
    if settings.drop_ruled_lines:
        lines = ruled_lines(kept, settings)
        kept &= ~lines
    stains = 0
    rust = np.zeros_like(kept)
    if settings.drop_rust:
        rust, stains = rust_mask(bgr, settings)
        kept &= ~rust
    kept, specks = drop_specks(kept, settings)

    out = np.full(gray.shape, 255, dtype=np.uint8)
    out[kept] = np.clip(normalised[kept] * 255.0, 0, 254).astype(np.uint8)

    total = kept.size
    ink = float(kept.sum()) / total
    candidates = float((darkness >= float(low)).sum()) / total
    metrics = {
        "threshold_low": round(low, 4),
        "threshold_high": round(high, 4),
        "separation": round(separation, 4),
        "ink_ratio": round(ink, 5),
        "removed_ratio": round(max(candidates - ink, 0.0), 5),
        "ruled_line_pixels": int(lines.sum()),
        "specks_dropped": specks,
        "rust_areas_dropped": stains,
    }
    flags = []
    if ink < settings.flag_min_ink:
        flags.append("little ink kept: blank page or recto erased")
    if ink > settings.flag_max_ink:
        flags.append("a lot of ink kept: show-through or background may remain")
    if separation < settings.flag_min_separation:
        flags.append("show-through and ink are hard to tell apart")

    panel = _debug_panel(bgr, strong, weak, rust, kept, out) if debug else None
    return Result(image=out, metrics=metrics, flags=flags, debug=panel)


def _debug_panel(bgr, strong, weak, rust, kept, out) -> np.ndarray:
    """Original | classes | output. Classes: black = kept ink, blue = strong
    seed, red = removed show-through, orange = removed rust."""
    classes = np.full(bgr.shape, 255, dtype=np.uint8)
    classes[weak & ~kept] = (60, 60, 230)
    classes[weak & rust] = (0, 150, 255)
    classes[kept] = (0, 0, 0)
    classes[strong & kept] = (160, 60, 0)
    return np.hstack([bgr, classes, cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)])

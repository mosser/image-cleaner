"""The steps of the cleaning pipeline, in the order they run.

A `Page` carries the state from step to step: each step reads what earlier
steps set, sets its own fields, and records its metrics. A step checks that
what it needs is there, so a step put too early fails with a clear message.
Each step receives only its own settings, when it is built.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar, Protocol

import cv2
import numpy as np
from scipy import ndimage
from skimage.filters import threshold_multiotsu


@dataclass
class Page:
    """A page going through the pipeline."""

    bgr: np.ndarray  # the scan, BGR uint8
    gray: np.ndarray  # the scan, grayscale uint8
    normalised: np.ndarray | None = None  # gray divided by the paper colour, in [0, 1]
    darkness: np.ndarray | None = None  # 1 - normalised: 0 = paper, 1 = black
    low: float | None = None  # weak threshold on darkness
    high: float | None = None  # strong threshold on darkness
    strong: np.ndarray | None = None  # pixels at least as dark as `high`
    weak: np.ndarray | None = None  # pixels at least as dark as `low`
    kept: np.ndarray | None = None  # recto ink kept so far
    removed: dict[str, np.ndarray] = field(default_factory=dict)  # removed pixels, by step
    metrics: dict = field(default_factory=dict)

    @classmethod
    def from_bgr(cls, bgr: np.ndarray) -> Page:
        if bgr.ndim == 2:
            bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
        return cls(bgr=bgr, gray=cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))

    def need(self, who: str, *names: str) -> None:
        """Fail clearly if an earlier step has not set these fields."""
        missing = [name for name in names if getattr(self, name) is None]
        if missing:
            raise RuntimeError(
                f"{who} needs {', '.join(missing)}: the step that sets it must come earlier"
            )


class Step(Protocol):
    name: ClassVar[str]

    def apply(self, page: Page) -> None: ...


# 1. Flatten paper ------------------------------------------------------------


def estimate_background(gray: np.ndarray, window: int) -> np.ndarray:
    """Paper colour at each pixel: a local maximum filter erases the ink,
    a median filter smooths the result. Computed at reduced scale."""
    h, w = gray.shape
    scale = max(1, window // 8)
    small = cv2.resize(gray, (max(1, w // scale), max(1, h // scale)), interpolation=cv2.INTER_AREA)
    k = max(3, (window // scale) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    paper = cv2.dilate(small, kernel)
    paper = cv2.medianBlur(paper, min(k, 255))
    return cv2.resize(paper, (w, h), interpolation=cv2.INTER_LINEAR)


@dataclass(frozen=True)
class FlattenPaper:
    """Estimate the paper colour at each pixel and divide it out, so that
    yellowing, stains and folds disappear."""

    name: ClassVar[str] = "flatten paper"
    window: float  # fraction of the page's shorter side

    def apply(self, page: Page) -> None:
        window = max(9, round(self.window * min(page.gray.shape)))
        paper = estimate_background(page.gray, window).astype(np.float32)
        page.normalised = np.clip(page.gray.astype(np.float32) / np.maximum(paper, 1.0), 0.0, 1.0)
        page.darkness = 1.0 - page.normalised


# 2. Split darkness -----------------------------------------------------------


@dataclass(frozen=True)
class SplitDarkness:
    """Three-class Otsu split of the page's darkness into paper,
    show-through and ink, giving the page's own weak and strong thresholds."""

    name: ClassVar[str] = "split darkness"
    low_ratio: float  # where the weak threshold sits between the two Otsu thresholds
    min_strong_darkness: float  # so that a blank page is not turned into ink

    def apply(self, page: Page) -> None:
        page.need(self.name, "darkness")
        sample = page.darkness[::2, ::2].ravel()
        try:
            t1, t2 = map(float, threshold_multiotsu(sample, classes=3, nbins=256))
        except ValueError:  # flat image: a single grey level
            t1 = t2 = 1.0
        page.high = max(t2, self.min_strong_darkness)
        page.low = min(t1 + self.low_ratio * (t2 - t1), page.high)
        page.metrics["threshold_low"] = round(page.low, 4)
        page.metrics["threshold_high"] = round(page.high, 4)
        page.metrics["separation"] = round(t2 - t1, 4)


# 3. Keep recto ink -----------------------------------------------------------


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


@dataclass(frozen=True)
class KeepRectoInk:
    """The darkest strokes are seeds; kept ink grows from them, a few pixels
    at most, into fainter pixels. Show-through is faint and blurred, so it
    rarely reaches the strong threshold and is left out."""

    name: ClassVar[str] = "keep recto ink"
    growth_radius: int  # in pixels

    def apply(self, page: Page) -> None:
        page.need(self.name, "darkness", "low", "high")
        page.strong = page.darkness >= page.high
        page.weak = page.darkness >= page.low
        page.kept = grow(page.strong, page.weak, self.growth_radius)


# 4. Remove ruled lines -------------------------------------------------------


def ruled_lines(mask: np.ndarray, min_length: float, max_thickness: int) -> np.ndarray:
    """Pixels of long, thin horizontal runs that no thicker stroke covers."""
    vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max_thickness + 1))
    thick = cv2.morphologyEx(mask.view(np.uint8), cv2.MORPH_OPEN, vertical).astype(bool)
    length = max(15, round(min_length * mask.shape[1]))
    horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1))
    thin = (mask & ~thick).view(np.uint8)
    return cv2.morphologyEx(thin, cv2.MORPH_OPEN, horizontal).astype(bool)


@dataclass(frozen=True)
class RemoveRuledLines:
    """Remove long, thin horizontal runs where no thicker stroke covers them."""

    name: ClassVar[str] = "remove ruled lines"
    min_length: float  # fraction of the page width
    max_thickness: int  # in pixels

    def apply(self, page: Page) -> None:
        page.need(self.name, "kept")
        lines = ruled_lines(page.kept, self.min_length, self.max_thickness)
        page.kept &= ~lines
        page.removed["ruled lines"] = lines
        page.metrics["ruled_line_pixels"] = int(lines.sum())


# 5. Remove rust --------------------------------------------------------------


def rust_mask(bgr: np.ndarray, region_redness: float, min_redness: float,
              hue_max: float) -> tuple[np.ndarray, int]:
    """Pixels of rust stains, and how many rust areas. See `Settings` for the rule."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    a = lab[..., 1].astype(np.int16) - 128
    b = lab[..., 2].astype(np.int16) - 128
    # Few pixels are red enough: compute the hue angle for those only.
    reddish = a >= region_redness
    hue = np.degrees(np.arctan2(b[reddish], a[reddish]))
    reddish[reddish] = (hue >= 0) & (hue <= hue_max)
    count, labels = cv2.connectedComponents(reddish.view(np.uint8), connectivity=8)
    if count <= 1:
        return np.zeros(reddish.shape, dtype=bool), 0
    median = np.asarray(ndimage.median(a[reddish], labels[reddish], index=np.arange(1, count)))
    is_rust = np.zeros(count, dtype=bool)
    is_rust[1:] = median >= min_redness
    return is_rust[labels], int(is_rust.sum())


@dataclass(frozen=True)
class RemoveRust:
    """Remove the reddish areas whose median redness (Lab a*) is that of rust.
    Reddish-brown ink is much less red; black ink crossing a stain is not
    reddish, so it never belongs to a rust area and is kept."""

    name: ClassVar[str] = "remove rust"
    region_redness: float
    min_redness: float
    hue_max: float

    def apply(self, page: Page) -> None:
        page.need(self.name, "kept")
        rust, areas = rust_mask(page.bgr, self.region_redness, self.min_redness, self.hue_max)
        page.kept &= ~rust
        page.removed["rust"] = rust
        page.metrics["rust_areas_dropped"] = areas


# 6. Remove specks ------------------------------------------------------------


def drop_specks(mask: np.ndarray, min_area: int) -> tuple[np.ndarray, int]:
    """Remove connected components smaller than `min_area` pixels."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.view(np.uint8), connectivity=8)
    if count <= 1:
        return mask, 0
    drop = stats[:, cv2.CC_STAT_AREA] < min_area
    drop[0] = False
    return mask & ~drop[labels], int(drop.sum())


@dataclass(frozen=True)
class RemoveSpecks:
    """Remove tiny connected components."""

    name: ClassVar[str] = "remove specks"
    min_area: int  # in pixels

    def apply(self, page: Page) -> None:
        page.need(self.name, "kept")
        kept, specks = drop_specks(page.kept, self.min_area)
        page.removed["specks"] = page.kept & ~kept
        page.kept = kept
        page.metrics["specks_dropped"] = specks

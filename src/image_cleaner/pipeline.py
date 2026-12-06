"""Single-page cleaning: keep the recto ink, drop the verso show-through.

The pipeline is the list of steps `build_pipeline` returns; each step is
described in `steps.py`, and the numbers match the README's diagram.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import Settings
from .steps import (
    FlattenPaper,
    KeepRectoInk,
    Page,
    RemoveRuledLines,
    RemoveRust,
    RemoveSpecks,
    SplitDarkness,
    Step,
)


@dataclass
class Result:
    """Output of cleaning one page."""

    image: np.ndarray  # grayscale uint8, recto ink on white
    metrics: dict
    flags: list[str]  # reasons to review the page; empty if none
    page: Page = field(repr=False)  # the state after the last step

    def debug_panel(self) -> np.ndarray:
        """Original | classes | output, side by side (BGR uint8). Classes:
        black = kept ink, blue = strong seed, red = removed show-through,
        orange = removed rust."""
        page = self.page
        classes = np.full(page.bgr.shape, 255, dtype=np.uint8)
        classes[page.weak & ~page.kept] = (60, 60, 230)
        if "rust" in page.removed:
            classes[page.weak & page.removed["rust"]] = (0, 150, 255)
        classes[page.kept] = (0, 0, 0)
        classes[page.strong & page.kept] = (160, 60, 0)
        return np.hstack([page.bgr, classes, cv2.cvtColor(self.image, cv2.COLOR_GRAY2BGR)])


def build_pipeline(settings: Settings) -> list[Step]:
    """The steps to run, in order. A step that is turned off is left out."""
    steps: list[Step] = [
        FlattenPaper(settings.background_window),  # 1
        SplitDarkness(settings.low_ratio, settings.min_strong_darkness),  # 2
        KeepRectoInk(settings.growth_radius),  # 3
    ]
    if settings.drop_ruled_lines:  # 4
        steps.append(RemoveRuledLines(settings.ruled_line_min_length,
                                      settings.ruled_line_max_thickness))
    if settings.drop_rust:  # 5
        steps.append(RemoveRust(settings.rust_region_redness, settings.rust_min_redness,
                                settings.rust_hue_max))
    steps.append(RemoveSpecks(settings.min_component_area))  # 6
    return steps


def clean(bgr: np.ndarray, settings: Settings) -> Result:
    """Clean one page given as a BGR uint8 image."""
    page = Page.from_bgr(bgr)
    for step in build_pipeline(settings):
        step.apply(page)
    page.need("rendering", "normalised", "kept", "weak")

    out = np.full(page.gray.shape, 255, dtype=np.uint8)
    out[page.kept] = np.clip(page.normalised[page.kept] * 255.0, 0, 254).astype(np.uint8)

    ink = float(page.kept.sum()) / page.kept.size
    candidates = float(page.weak.sum()) / page.kept.size
    page.metrics["ink_ratio"] = round(ink, 5)
    page.metrics["removed_ratio"] = round(max(candidates - ink, 0.0), 5)

    return Result(image=out, metrics=page.metrics, flags=review(page, settings), page=page)


def review(page: Page, settings: Settings) -> list[str]:
    """Reasons to have a person look at the cleaned page."""
    ink = page.metrics["ink_ratio"]
    flags = []
    if ink < settings.flag_min_ink:
        flags.append("little ink kept: blank page or recto erased")
    if ink > settings.flag_max_ink:
        flags.append("a lot of ink kept: show-through or background may remain")
    if page.metrics.get("separation", 1.0) < settings.flag_min_separation:
        flags.append("show-through and ink are hard to tell apart")
    return flags


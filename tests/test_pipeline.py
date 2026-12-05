import cv2
import numpy as np
import pytest

from image_cleaner.config import Settings
from image_cleaner.pipeline import clean
from synthetic import PAPER_BGR, make_page


def kept(result) -> np.ndarray:
    return result.image < 255


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("ink", [(70, 40, 30), (150, 60, 20)], ids=["brown", "blue"])
def test_recto_is_kept_and_show_through_removed(seed, ink):
    scan, recto, verso_only = make_page(seed=seed, recto_ink=ink)
    result = clean(scan, Settings())
    core = cv2.erode(recto.view(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    recall = (kept(result) & core).sum() / core.sum()
    leftover = (kept(result) & verso_only).sum() / verso_only.sum()
    assert recall > 0.99, f"recto ink lost: recall {recall:.3f}"
    assert leftover < 0.02, f"show-through kept: {leftover:.3f}"
    assert result.flags == []


def test_output_is_grayscale_on_white():
    scan, _, _ = make_page()
    result = clean(scan, Settings())
    assert result.image.dtype == np.uint8 and result.image.ndim == 2
    assert result.image.shape == scan.shape[:2]
    assert np.median(result.image) == 255


def test_blank_page_is_flagged():
    page = np.full((400, 300, 3), PAPER_BGR, dtype=np.uint8)
    result = clean(page, Settings())
    assert not kept(result).any()
    assert any("little ink" in flag for flag in result.flags)


RUST_BGR = (30, 45, 140)  # dark orange-red, as measured on stained scans


def test_rust_stain_is_removed_and_ink_crossing_it_is_kept():
    scan, recto, _ = make_page(verso_strength=0.0)
    stain = np.zeros(recto.shape, dtype=bool)
    stain[20:200, 300:312] = True  # a staple leg, crossing several lines
    under_ink = stain & ~cv2.dilate(recto.view(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    scan[under_ink] = RUST_BGR  # the ink was written over the stain
    result = clean(scan, Settings())
    core = cv2.erode(recto.view(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    assert (kept(result) & core).sum() / core.sum() > 0.99
    assert (kept(result) & under_ink).sum() / under_ink.sum() < 0.02
    assert result.metrics["rust_areas_dropped"] >= 1


def test_rust_removal_can_be_disabled():
    scan, _, _ = make_page(verso_strength=0.0)
    scan[20:200, 300:312] = RUST_BGR
    result = clean(scan, Settings(drop_rust=False))
    assert kept(result)[20:200, 300:312].mean() > 0.9


def test_reddish_brown_ink_is_kept():
    scan, recto, _ = make_page(recto_ink=(40, 60, 120), verso_strength=0.0)
    result = clean(scan, Settings())
    core = cv2.erode(recto.view(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    assert (kept(result) & core).sum() / core.sum() > 0.99


def test_debug_panel_is_three_images_wide():
    scan, _, _ = make_page(shape=(200, 300))
    result = clean(scan, Settings(), debug=True)
    assert result.debug.shape == (200, 900, 3)

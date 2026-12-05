"""Synthetic scans with a known recto: paper, recto ink, mirrored verso show-through."""

from __future__ import annotations

import cv2
import numpy as np

PAPER_BGR = (190, 225, 240)  # yellowed paper


def _text_mask(shape: tuple[int, int], seed: int, thickness: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mask = np.zeros(shape, dtype=np.uint8)
    h, w = shape
    for y in range(60, h - 30, 55):
        x = 30
        while x < w - 120:
            word = "".join(rng.choice(list("abcdefghklmnorsuwxyz"), size=rng.integers(3, 7)))
            cv2.putText(mask, word, (x, y), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.1, 255, thickness, cv2.LINE_AA)
            x += 40 + 22 * len(word)
    return mask > 127


def make_page(shape=(700, 900), seed=0, recto_ink=(70, 40, 30), verso_strength=0.35):
    """Return (bgr scan, recto ground-truth mask, verso-only mask)."""
    h, w = shape
    rng = np.random.default_rng(seed)
    paper = np.empty((h, w, 3), dtype=np.float32)
    paper[:] = PAPER_BGR
    # uneven yellowing and noise
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    paper *= (1.0 - 0.08 * (xx / w))[..., None]
    paper += rng.normal(0, 3, paper.shape)

    recto = _text_mask(shape, seed, thickness=3)
    verso = np.fliplr(_text_mask(shape, seed + 1000, thickness=3))
    verso_soft = cv2.GaussianBlur(verso.astype(np.float32), (0, 0), 1.6) * verso_strength

    # show-through: a faint, blurred, multiplicative shadow of the verso ink
    scan = paper * (1.0 - verso_soft[..., None] * (1.0 - np.array(recto_ink, np.float32) / 255.0))
    ink = np.array(recto_ink, dtype=np.float32)
    recto_soft = cv2.GaussianBlur(recto.astype(np.float32), (0, 0), 0.6)[..., None]
    scan = scan * (1 - recto_soft) + ink * recto_soft
    scan = np.clip(scan, 0, 255).astype(np.uint8)
    return scan, recto, verso & ~cv2.dilate(recto.view(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)

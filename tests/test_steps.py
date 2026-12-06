import numpy as np
import pytest

from image_cleaner.config import Settings
from image_cleaner.pipeline import build_pipeline
from image_cleaner.steps import (
    FlattenPaper,
    KeepRectoInk,
    Page,
    RemoveRuledLines,
    RemoveRust,
    RemoveSpecks,
    SplitDarkness,
)


def names(steps) -> list[str]:
    return [type(step).__name__ for step in steps]


def test_default_pipeline_runs_every_step_in_order():
    assert names(build_pipeline(Settings())) == [
        "FlattenPaper", "SplitDarkness", "KeepRectoInk",
        "RemoveRuledLines", "RemoveRust", "RemoveSpecks",
    ]


def test_steps_turned_off_are_left_out():
    steps = build_pipeline(Settings(drop_rust=False, drop_ruled_lines=False))
    assert names(steps) == ["FlattenPaper", "SplitDarkness", "KeepRectoInk", "RemoveSpecks"]


def test_each_step_gets_its_own_settings():
    settings = Settings(growth_radius=2, min_component_area=30)
    steps = {type(s): s for s in build_pipeline(settings)}
    assert steps[KeepRectoInk] == KeepRectoInk(growth_radius=2)
    assert steps[RemoveSpecks] == RemoveSpecks(min_area=30)


def test_a_step_out_of_order_fails_clearly():
    page = Page.from_bgr(np.full((50, 50, 3), 200, dtype=np.uint8))
    with pytest.raises(RuntimeError, match="keep recto ink needs darkness, low, high"):
        KeepRectoInk(growth_radius=3).apply(page)


def test_a_step_can_be_tested_alone():
    page = Page.from_bgr(np.full((40, 40, 3), 255, dtype=np.uint8))
    page.kept = np.zeros((40, 40), dtype=bool)
    page.kept[5:25, 5:25] = True  # a stroke
    page.kept[35, 35] = True  # a speck
    RemoveSpecks(min_area=12).apply(page)
    assert page.kept[5:25, 5:25].all() and not page.kept[35, 35]
    assert page.removed["specks"].sum() == 1
    assert page.metrics["specks_dropped"] == 1


def test_steps_record_their_metrics():
    rng = np.random.default_rng(0)
    page = Page.from_bgr(rng.integers(0, 256, (60, 80, 3), dtype=np.uint8))
    for step in [FlattenPaper(0.03), SplitDarkness(0.4, 0.25), KeepRectoInk(6),
                 RemoveRuledLines(0.08, 3), RemoveRust(15.0, 28.0, 60.0), RemoveSpecks(12)]:
        step.apply(page)
    assert set(page.metrics) == {
        "threshold_low", "threshold_high", "separation",
        "ruled_line_pixels", "rust_areas_dropped", "specks_dropped",
    }

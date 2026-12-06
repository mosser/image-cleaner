"""Settings of the cleaning pipeline, read from an optional TOML file."""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Tunable parameters. Defaults are cautious: keep recto ink first."""

    # Paper flattening: size of the window used to estimate the paper colour,
    # as a fraction of the page's shorter side.
    background_window: float = 0.03

    # Hysteresis thresholding on darkness (0 = paper, 1 = black).
    # The page's own thresholds come from a three-class Otsu split
    # (paper / show-through / ink); `low_ratio` places the weak threshold
    # between the two Otsu thresholds (0 = paper/show-through threshold,
    # 1 = show-through/ink threshold). Lower keeps more faint recto ink.
    low_ratio: float = 0.4
    # How far (in pixels) kept ink may grow from strong seeds into weak pixels.
    growth_radius: int = 6
    # Lower bound for the strong threshold, so a blank page is not turned
    # into ink by Otsu.
    min_strong_darkness: float = 0.25

    # Connected components smaller than this (in pixels) are dropped.
    min_component_area: int = 12

    # Rust stains (left by old staples). Reddish areas of the scan (Lab a* at
    # least `rust_region_redness`, hue angle within `rust_hue_max` degrees of
    # pure red) are measured one connected area at a time: an area whose median
    # a* reaches `rust_min_redness` is rust and its pixels are removed. Rust
    # sits around a* 35, reddish-brown ink around a* 15, and black ink crossing
    # a stain is not reddish, so it never belongs to a rust area and is kept.
    drop_rust: bool = True
    rust_region_redness: float = 15.0
    rust_min_redness: float = 28.0
    rust_hue_max: float = 60.0

    # Ruled lines: long, thin horizontal runs removed where no stroke crosses.
    drop_ruled_lines: bool = True
    ruled_line_min_length: float = 0.08  # fraction of page width
    ruled_line_max_thickness: int = 3

    # Pages are flagged for review when these bounds are crossed.
    flag_min_ink: float = 0.005
    flag_max_ink: float = 0.25
    flag_min_separation: float = 0.12

    def __post_init__(self) -> None:
        """Each value must have the type of its default; an int is accepted,
        and converted, where a float is expected."""
        for f in fields(self):
            expected, value = type(f.default), getattr(self, f.name)
            if expected is float and type(value) is int:
                object.__setattr__(self, f.name, float(value))
            elif type(value) is not expected:
                raise ValueError(f"setting {f.name!r} must be {expected.__name__}")

    def fingerprint(self) -> str:
        """Short, stable hash of the settings."""
        payload = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    def to_toml(self) -> str:
        lines = []
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, bool):
                rendered = "true" if value else "false"
            else:
                rendered = repr(value)
            lines.append(f"{f.name} = {rendered}")
        return "\n".join(lines) + "\n"


def load_settings(path: Path | None) -> Settings:
    """Read settings from a TOML file; missing keys keep their default."""
    if path is None:
        return Settings()
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    unknown = sorted(set(data) - {f.name for f in fields(Settings)})
    if unknown:
        raise ValueError(f"unknown setting(s) in {path}: {', '.join(unknown)}")
    try:
        return Settings(**data)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from None

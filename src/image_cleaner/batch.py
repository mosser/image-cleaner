"""Batch processing of a flat folder of scans, restartable by file name.

Output folder layout, for an input `<name>.<ext>`:

    <name>.png           the cleaned page
    <name>.json          metrics and flags; written last, it marks the page done
    debug/<name>.jpg     with --debug: original | classes | output
    settings.toml        the settings every page of this folder was cleaned with
    logs/run-<time>.log  one log per run

No file is ever replaced: each one is written to a temporary name and then
linked into place only if its final name is free. Input files are only read.
A run skips the pages whose `.json` exists, so running the same command again
resumes an interrupted job and retries the pages that failed.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import __version__
from .config import Settings
from .pipeline import clean

INPUT_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
SETTINGS_FILE = "settings.toml"
TMP_SUFFIX = ".tmp"

log = logging.getLogger("image_cleaner")


class BatchError(Exception):
    """A problem that stops the batch before any page is processed."""


@dataclass(frozen=True)
class Summary:
    total: int
    skipped: int
    done: int
    failed: int
    flagged: int


def discover(input_dir: Path) -> list[Path]:
    """Scans at the top level of `input_dir`, sorted by name."""
    pages = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in INPUT_EXTENSIONS
    )
    by_stem: dict[str, list[str]] = {}
    for p in pages:
        by_stem.setdefault(p.stem, []).append(p.name)
    clashes = [names for names in by_stem.values() if len(names) > 1]
    if clashes:
        listed = "; ".join(", ".join(names) for names in clashes)
        raise BatchError(f"input files would share an output name: {listed}")
    return pages


def write_new(path: Path, data: bytes) -> bool:
    """Write `data` to `path` unless it exists. Never replaces a file.
    Returns False if `path` already existed."""
    if path.exists():
        return False
    tmp = path.with_name(f".{path.name}.{os.getpid()}{TMP_SUFFIX}")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(tmp, path)  # fails if `path` exists: no replacement, ever
    except FileExistsError:
        return False
    except OSError as err:  # file systems without hard links (e.g. exFAT)
        if err.errno not in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EXDEV):
            raise
        if path.exists():
            return False
        os.rename(tmp, path)
        return True
    finally:
        tmp.unlink(missing_ok=True)
    return True


def remove_stale_temporaries(output_dir: Path) -> None:
    """Temporary files left by an interrupted run are ours: delete them."""
    for folder in (output_dir, output_dir / "debug"):
        if folder.is_dir():
            for tmp in folder.glob(f".*{TMP_SUFFIX}"):
                tmp.unlink(missing_ok=True)


def check_settings(output_dir: Path, settings: Settings) -> None:
    """Record the settings in the output folder, or check they are the same
    as the ones recorded: one folder never mixes pages cleaned differently."""
    recorded = output_dir / SETTINGS_FILE
    wanted = settings.to_toml()
    if write_new(recorded, wanted.encode("utf-8")):
        return
    if recorded.read_text(encoding="utf-8") != wanted:
        raise BatchError(
            f"{output_dir} was cleaned with other settings (see {recorded}); "
            "use a new output folder, or the same settings to resume"
        )


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot decode image {path.name}")
    return image


def encode(image: np.ndarray, ext: str, params: tuple[int, ...] = ()) -> bytes:
    ok, buffer = cv2.imencode(ext, image, list(params))
    if not ok:
        raise ValueError(f"cannot encode {ext} image")
    return buffer.tobytes()


def process_page(source: Path, output_dir: Path, settings: Settings, debug: bool) -> dict:
    """Clean one page and write its files. Runs in a worker process."""
    started = time.monotonic()
    raw = source.read_bytes()
    result = clean(read_image(source), settings, debug=debug)
    write_new(output_dir / f"{source.stem}.png", encode(result.image, ".png"))
    if debug and result.debug is not None:
        (output_dir / "debug").mkdir(exist_ok=True)
        write_new(
            output_dir / "debug" / f"{source.stem}.jpg",
            encode(result.debug, ".jpg", (cv2.IMWRITE_JPEG_QUALITY, 85)),
        )
    record = {
        "source": source.name,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "output": f"{source.stem}.png",
        "tool_version": __version__,
        "settings": settings.fingerprint(),
        "seconds": round(time.monotonic() - started, 2),
        "metrics": result.metrics,
        "flags": result.flags,
    }
    payload = json.dumps(record, indent=2, ensure_ascii=False) + "\n"
    write_new(output_dir / f"{source.stem}.json", payload.encode("utf-8"))
    return record


def run(
    input_dir: Path,
    output_dir: Path,
    settings: Settings,
    jobs: int = 1,
    debug: bool = False,
    progress=print,
) -> Summary:
    input_dir, output_dir = input_dir.resolve(), output_dir.resolve()
    if not input_dir.is_dir():
        raise BatchError(f"input folder not found: {input_dir}")
    if input_dir == output_dir:
        raise BatchError("the output folder must differ from the input folder")
    pages = discover(input_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    check_settings(output_dir, settings)
    remove_stale_temporaries(output_dir)
    _start_log(output_dir)
    log.info("image-cleaner %s, settings %s, %d page(s) in %s",
             __version__, settings.fingerprint(), len(pages), input_dir)

    todo = [p for p in pages if not (output_dir / f"{p.stem}.json").exists()]
    skipped = len(pages) - len(todo)
    if skipped:
        log.info("%d page(s) already done, skipped", skipped)
        progress(f"{skipped} page(s) already done, skipped")

    done = failed = flagged = 0
    width = len(str(len(todo)))

    def report(index: int, source: Path, record: dict | None, error: BaseException | None) -> None:
        nonlocal done, failed, flagged
        prefix = f"[{index:>{width}}/{len(todo)}] {source.name}"
        if error is not None:
            failed += 1
            log.error("%s: failed: %s", source.name, error)
            progress(f"{prefix}: FAILED ({error})")
            return
        done += 1
        if record["flags"]:
            flagged += 1
            log.warning("%s: flagged: %s", source.name, "; ".join(record["flags"]))
            progress(f"{prefix}: flagged ({'; '.join(record['flags'])})")
        else:
            log.info("%s: done", source.name)
            progress(f"{prefix}: done")

    if jobs <= 1:
        for index, source in enumerate(todo, 1):
            try:
                record = process_page(source, output_dir, settings, debug)
            except Exception as error:  # one bad page must not stop the batch
                report(index, source, None, error)
            else:
                report(index, source, record, None)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(process_page, s, output_dir, settings, debug): s for s in todo}
            for index, future in enumerate(as_completed(futures), 1):
                source = futures[future]
                try:
                    record = future.result()
                except Exception as error:
                    report(index, source, None, error)
                else:
                    report(index, source, record, None)

    summary = Summary(len(pages), skipped, done, failed, flagged)
    log.info("finished: %s", summary)
    return summary


def _start_log(output_dir: Path) -> None:
    logs = output_dir / "logs"
    logs.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = logs / f"run-{stamp}.log"
    suffix = 1
    while path.exists():
        suffix += 1
        path = logs / f"run-{stamp}-{suffix}.log"
    for handler in list(log.handlers):
        log.removeHandler(handler)
        handler.close()
    handler = logging.FileHandler(path, mode="x", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


def read_records(output_dir: Path) -> list[dict]:
    records = []
    for path in sorted(output_dir.glob("*.json")):
        try:
            records.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    return records

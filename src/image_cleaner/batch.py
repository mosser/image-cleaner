"""Batch processing of a flat folder of scans, restartable by file name.

Output folder layout, for an input `<name>.<ext>`:

    <name>.png           the cleaned page
    <name>.json          metrics and flags; written last, it marks the page done
    debug/<name>.jpg     original | classes | output, side by side: for every
                         page flagged for review, and for all pages with --debug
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
from collections.abc import Callable, Iterator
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
log.setLevel(logging.INFO)


class BatchError(Exception):
    """A problem that stops the batch before any page is processed."""


@dataclass(frozen=True)
class Summary:
    total: int
    skipped: int
    done: int
    failed: int
    flagged: int


@dataclass(frozen=True)
class PageEvent:
    """What happened to one page, as `run` reports it."""

    index: int  # 1-based, in order of completion
    total: int  # pages to clean in this run
    source: Path
    record: dict | None  # None if the page failed
    error: Exception | None = None


@dataclass(frozen=True)
class PageFiles:
    """The output files of one source page. The record is written last:
    a page is done when its record exists."""

    image: Path
    record: Path
    debug: Path

    @classmethod
    def of(cls, source: Path, output_dir: Path) -> PageFiles:
        stem = source.stem
        return cls(output_dir / f"{stem}.png", output_dir / f"{stem}.json",
                   output_dir / "debug" / f"{stem}.jpg")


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


def decode(raw: bytes, name: str) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot decode image {name}")
    return image


def encode(image: np.ndarray, ext: str, params: tuple[int, ...] = ()) -> bytes:
    ok, buffer = cv2.imencode(ext, image, list(params))
    if not ok:
        raise ValueError(f"cannot encode {ext} image")
    return buffer.tobytes()


def process_page(source: Path, output_dir: Path, settings: Settings, debug: bool) -> dict:
    """Clean one page and write its files. Runs in a worker process."""
    started = time.monotonic()
    files = PageFiles.of(source, output_dir)
    raw = source.read_bytes()  # read once: the hash is of the bytes cleaned
    result = clean(decode(raw, source.name), settings)
    write_new(files.image, encode(result.image, ".png"))
    keep_panel = debug or bool(result.flags)  # a reviewer needs to see why
    if keep_panel:
        files.debug.parent.mkdir(exist_ok=True)
        write_new(files.debug, encode(result.debug_panel(), ".jpg", (cv2.IMWRITE_JPEG_QUALITY, 85)))
    record = {
        "source": source.name,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "output": files.image.name,
        "debug": files.debug.relative_to(output_dir).as_posix() if keep_panel else None,
        "tool_version": __version__,
        "settings": settings.fingerprint(),
        "seconds": round(time.monotonic() - started, 2),
        "metrics": result.metrics,
        "flags": result.flags,
    }
    payload = json.dumps(record, indent=2, ensure_ascii=False) + "\n"
    write_new(files.record, payload.encode("utf-8"))
    return record


def _outcomes(todo: list[Path], output_dir: Path, settings: Settings, jobs: int,
              debug: bool) -> Iterator[tuple[Path, dict | None, Exception | None]]:
    """Clean the pages, one at a time or in worker processes, and yield
    (source, record, error) as each page finishes. A failure never stops the batch."""
    if jobs <= 1:
        for source in todo:
            try:
                yield source, process_page(source, output_dir, settings, debug), None
            except Exception as error:
                yield source, None, error
        return
    # One OpenCV thread per worker: the workers already use every core.
    with ProcessPoolExecutor(max_workers=jobs, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        futures = {pool.submit(process_page, s, output_dir, settings, debug): s for s in todo}
        for future in as_completed(futures):
            try:
                yield futures[future], future.result(), None
            except Exception as error:
                yield futures[future], None, error


def run(
    input_dir: Path,
    output_dir: Path,
    settings: Settings,
    jobs: int = 1,
    debug: bool = False,
    on_page: Callable[[PageEvent], None] | None = None,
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
    handler = _open_log(output_dir)
    log.addHandler(handler)
    try:
        log.info("image-cleaner %s, settings %s, %d page(s) in %s",
                 __version__, settings.fingerprint(), len(pages), input_dir)
        todo = [p for p in pages if not PageFiles.of(p, output_dir).record.exists()]
        skipped = len(pages) - len(todo)
        if skipped:
            log.info("%d page(s) already done, skipped", skipped)

        done = failed = flagged = 0
        outcomes = _outcomes(todo, output_dir, settings, jobs, debug)
        for index, (source, record, error) in enumerate(outcomes, 1):
            if error is not None:
                failed += 1
                log.error("%s: failed: %s", source.name, error)
            else:
                done += 1
                if record["flags"]:
                    flagged += 1
                    log.warning("%s: flagged: %s", source.name, "; ".join(record["flags"]))
                else:
                    log.info("%s: done", source.name)
            if on_page is not None:
                on_page(PageEvent(index, len(todo), source, record, error))

        summary = Summary(len(pages), skipped, done, failed, flagged)
        log.info("finished: %s", summary)
        return summary
    finally:
        log.removeHandler(handler)
        handler.close()


def _open_log(output_dir: Path) -> logging.Handler:
    """A handler writing to a new logs/run-<time>.log file."""
    logs = output_dir / "logs"
    logs.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = logs / f"run-{stamp}.log"
    suffix = 1
    while path.exists():
        suffix += 1
        path = logs / f"run-{stamp}-{suffix}.log"
    handler = logging.FileHandler(path, mode="x", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    return handler


def read_record(path: Path) -> dict | None:
    """A page record, or None if the file is missing or is not a record."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return record if isinstance(record, dict) and "source" in record else None


def status(output_dir: Path, input_dir: Path | None = None) -> tuple[list[dict], list[Path] | None]:
    """The records of the pages done, and the pages still pending (None
    without `input_dir`). Done means the same thing as for `run`."""
    if input_dir is None:
        records = [read_record(p) for p in sorted(output_dir.glob("*.json"))]
        return [r for r in records if r is not None], None
    records, pending = [], []
    for page in discover(input_dir):
        record = read_record(PageFiles.of(page, output_dir).record)
        if record is None:
            pending.append(page)
        else:
            records.append(record)
    return records, pending

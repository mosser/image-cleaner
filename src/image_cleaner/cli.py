"""Command line: `image-cleaner run`, `report` and `settings`."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import __version__
from .batch import BatchError, PageEvent, run, status
from .config import Settings, load_settings


def _print_page(event: PageEvent) -> None:
    width = len(str(event.total))
    prefix = f"[{event.index:>{width}}/{event.total}] {event.source.name}"
    if event.error is not None:
        print(f"{prefix}: FAILED ({event.error})", flush=True)
    elif event.record["flags"]:
        print(f"{prefix}: flagged ({'; '.join(event.record['flags'])})", flush=True)
    else:
        print(f"{prefix}: done", flush=True)


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        settings = load_settings(args.config)
        summary = run(args.input, args.output, settings, jobs=args.jobs, debug=args.debug,
                      on_page=_print_page)
    except (BatchError, ValueError, OSError) as error:
        print(f"image-cleaner: {error}", file=sys.stderr)
        return 2
    print(
        f"{summary.total} page(s): {summary.done} cleaned now, {summary.skipped} already done, "
        f"{summary.failed} failed, {summary.flagged} flagged for review"
    )
    if summary.failed:
        print("Run the same command again to retry the failed pages.")
    return 1 if summary.failed else 0


def _cmd_report(args: argparse.Namespace) -> int:
    if not args.output.is_dir():
        print(f"image-cleaner: output folder not found: {args.output}", file=sys.stderr)
        return 2
    try:
        records, pending = status(args.output, args.input)
    except (BatchError, OSError) as error:
        print(f"image-cleaner: {error}", file=sys.stderr)
        return 2
    flagged = [r for r in records if r.get("flags")]
    line = f"{len(records)} page(s) done, {len(flagged)} flagged for review"
    if pending is not None:
        line += f", {len(pending)} pending"
    print(line)
    for record in flagged:
        panel = f" (see {record['debug']})" if record.get("debug") else ""
        print(f"{record['source']}: {'; '.join(record['flags'])}{panel}")
    return 0


def _cmd_settings(_: argparse.Namespace) -> int:
    print(Settings().to_toml(), end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="image-cleaner",
        description="Remove verso show-through from scanned pages, keeping the recto text "
                    "as grayscale ink on white.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    run_cmd = commands.add_parser(
        "run", help="clean every scan of a folder; run it again to resume",
        description="Clean every scan (jpg, png, tif) at the top level of INPUT into OUTPUT. "
                    "Input files are never modified and output files are never replaced: "
                    "running the same command again skips finished pages and retries failed ones.",
    )
    run_cmd.add_argument("input", type=Path, help="folder of scans")
    run_cmd.add_argument("output", type=Path, help="folder for the cleaned pages")
    run_cmd.add_argument("--config", type=Path, help="TOML file of settings (see `image-cleaner settings`)")
    run_cmd.add_argument("--jobs", "-j", type=int, default=os.cpu_count() or 1,
                         help="pages cleaned in parallel (default: number of CPUs)")
    run_cmd.add_argument("--debug", action="store_true",
                         help="write debug/<name>.jpg (original | classes | output) for every "
                              "page, not only for the pages flagged for review")
    run_cmd.set_defaults(handler=_cmd_run)

    report_cmd = commands.add_parser("report", help="list the pages flagged for review")
    report_cmd.add_argument("output", type=Path, help="output folder of a run")
    report_cmd.add_argument("--input", type=Path, help="input folder, to count pending pages")
    report_cmd.set_defaults(handler=_cmd_report)

    settings_cmd = commands.add_parser("settings", help="print the default settings as TOML")
    settings_cmd.set_defaults(handler=_cmd_settings)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)


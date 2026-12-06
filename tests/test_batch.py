import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from image_cleaner.batch import BatchError, discover, run, write_new
from image_cleaner.cli import main
from image_cleaner.config import Settings
from synthetic import PAPER_BGR, make_page


def digest(folder: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}


@pytest.fixture
def scans(tmp_path: Path) -> Path:
    folder = tmp_path / "scans"
    folder.mkdir()
    for i, ext in enumerate([".jpeg", ".png", ".tif"]):
        scan, _, _ = make_page(shape=(300, 400), seed=i)
        cv2.imwrite(str(folder / f"page-{i}{ext}"), scan)
    (folder / "notes.txt").write_text("not a scan")
    return folder


def test_run_cleans_every_scan_and_leaves_inputs_intact(scans, tmp_path):
    before = digest(scans)
    out = tmp_path / "out"
    summary = run(scans, out, Settings())
    assert (summary.total, summary.done, summary.failed) == (3, 3, 0)
    assert digest(scans) == before
    for i in range(3):
        image = cv2.imread(str(out / f"page-{i}.png"), cv2.IMREAD_UNCHANGED)
        assert image.ndim == 2
        record = json.loads((out / f"page-{i}.json").read_text())
        assert record["output"] == f"page-{i}.png"
        assert record["settings"] == Settings().fingerprint()
    assert (out / "settings.toml").read_text() == Settings().to_toml()
    assert len(list((out / "logs").glob("run-*.log"))) == 1


def test_second_run_skips_done_pages_and_replaces_nothing(scans, tmp_path):
    out = tmp_path / "out"
    run(scans, out, Settings())
    stamps = {p.name: p.stat().st_mtime_ns for p in out.iterdir() if p.is_file()}
    summary = run(scans, out, Settings())
    assert (summary.skipped, summary.done) == (3, 0)
    assert {p.name: p.stat().st_mtime_ns for p in out.iterdir() if p.is_file()} == stamps


def test_interrupted_page_is_resumed_without_replacing_its_image(scans, tmp_path):
    out = tmp_path / "out"
    run(scans, out, Settings())
    (out / "page-1.json").unlink()  # as if the run stopped before the record
    image_stamp = (out / "page-1.png").stat().st_mtime_ns
    summary = run(scans, out, Settings())
    assert (summary.skipped, summary.done) == (2, 1)
    assert (out / "page-1.json").exists()
    assert (out / "page-1.png").stat().st_mtime_ns == image_stamp


def test_failed_page_does_not_stop_the_batch_and_is_retried(scans, tmp_path):
    broken = scans / "page-9.jpg"
    broken.write_bytes(b"not an image")
    out = tmp_path / "out"
    summary = run(scans, out, Settings())
    assert (summary.done, summary.failed) == (3, 1)
    assert not (out / "page-9.json").exists()
    cv2.imwrite(str(broken), make_page(shape=(300, 400))[0])
    summary = run(scans, out, Settings())
    assert (summary.skipped, summary.done, summary.failed) == (3, 1, 0)


def test_flagged_page_keeps_its_side_by_side_image_without_debug(scans, tmp_path, capsys):
    cv2.imwrite(str(scans / "blank.png"), np.full((300, 400, 3), PAPER_BGR, dtype=np.uint8))
    out = tmp_path / "out"
    summary = run(scans, out, Settings())
    assert summary.flagged == 1
    assert [p.name for p in (out / "debug").iterdir()] == ["blank.jpg"]
    assert json.loads((out / "blank.json").read_text())["debug"] == "debug/blank.jpg"
    assert json.loads((out / "page-0.json").read_text())["debug"] is None
    assert main(["report", str(out)]) == 0
    assert "(see debug/blank.jpg)" in capsys.readouterr().out


def test_parallel_run(scans, tmp_path):
    summary = run(scans, tmp_path / "out", Settings(), jobs=2)
    assert (summary.done, summary.failed) == (3, 0)


def test_other_settings_are_refused_in_the_same_output_folder(scans, tmp_path):
    out = tmp_path / "out"
    run(scans, out, Settings())
    with pytest.raises(BatchError, match="other settings"):
        run(scans, out, Settings(growth_radius=2))


def test_output_folder_must_differ_from_input(scans):
    with pytest.raises(BatchError, match="must differ"):
        run(scans, scans, Settings())


def test_scans_sharing_a_name_are_refused(scans):
    cv2.imwrite(str(scans / "page-0.png"), make_page(shape=(100, 100))[0])
    with pytest.raises(BatchError, match="share an output name"):
        discover(scans)


def test_write_new_never_replaces(tmp_path):
    target = tmp_path / "file.bin"
    assert write_new(target, b"first")
    assert not write_new(target, b"second")
    assert target.read_bytes() == b"first"
    assert [p.name for p in tmp_path.iterdir()] == ["file.bin"]


def test_cli_run_and_report(scans, tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["run", str(scans), str(out), "--jobs", "1", "--debug"]) == 0
    assert len(list((out / "debug").glob("*.jpg"))) == 3
    assert main(["report", str(out), "--input", str(scans)]) == 0
    assert "3 page(s) done, 0 flagged for review, 0 pending" in capsys.readouterr().out


def test_cli_reports_bad_settings(scans, tmp_path, capsys):
    config = tmp_path / "bad.toml"
    config.write_text("no_such_setting = 1\n")
    assert main(["run", str(scans), str(tmp_path / "out"), "--config", str(config)]) == 2
    assert "unknown setting" in capsys.readouterr().err

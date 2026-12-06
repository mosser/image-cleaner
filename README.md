# image-cleaner

Prepares scans of old handwritten documents for automatic transcription.
The paper is thin, so each scan shows the writing of the other side (the verso) through the page.
`image-cleaner` keeps only the recto text and writes it as grayscale ink on a white background.

It also removes:

- rust stains left by old staples;
- faint ruled lines;
- paper colour, yellowing, folds and small specks.

When in doubt it keeps ink: losing a faint recto stroke is worse than leaving some show-through.

![The pipeline: a scan goes through four stages (flatten paper, split darkness, keep recto ink, remove non-text) and becomes a grayscale PNG with a JSON record.](docs/pipeline.svg)

## Install

Requires Python 3.14 and [pipenv](https://pipenv.pypa.io/). Dependencies are pinned in `Pipfile`.

```sh
pipenv install            # add --dev to run the tests
pipenv shell              # a shell with the image-cleaner command; leave it with `exit`
image-cleaner --help
```

The commands below are typed in that shell.

## Use

```sh
image-cleaner run scans/ cleaned/
```

`scans/` is a flat folder of `.jpg`, `.jpeg`, `.png`, `.tif` or `.tiff` files.
Each `scans/<name>.<ext>` gives:

| File | Content |
|---|---|
| `cleaned/<name>.png` | the cleaned page, grayscale |
| `cleaned/<name>.json` | source checksum, settings, metrics, and the reasons it was flagged for review, if any |
| `cleaned/debug/<name>.jpg` | original, pixel classes and output side by side: for every page flagged for review, and for all pages with `--debug` |
| `cleaned/settings.toml` | the settings used for every page of this folder |
| `cleaned/logs/run-<time>.log` | one log per run |

Options: `--jobs N` cleans N pages in parallel (default: all CPUs), `--config FILE` reads settings from a TOML file, `--debug` writes the side-by-side image for every page, not only for the flagged ones.

### Restarting a job

Run the same command again.
Pages with a `.json` file are done and skipped; the others, including the pages that failed, are cleaned.
Nothing is ever replaced: input files are only read, and an output file is written only if its name is free.

The settings are recorded in `cleaned/settings.toml`.
A run with different settings is refused in that folder: use a new output folder to try other settings.

### Reviewing

```sh
image-cleaner report cleaned/ --input scans/
```

prints how many pages are done and pending, and lists the pages flagged for review:

- very little ink kept (blank page, or recto erased);
- a lot of ink kept (show-through or background may remain);
- show-through and ink hard to tell apart.

Each flagged page comes with its side-by-side image in `cleaned/debug/`, whose path the report gives, so the reviewer can see what was kept and removed.

### Settings

```sh
image-cleaner settings > my-settings.toml
```

prints the defaults, each documented in [config.py](src/image_cleaner/config.py).
A settings file may contain only the values to change.

In the side-by-side images, the middle panel shows black for kept ink, blue for the darkest strokes the kept ink grows from, red for removed show-through, and orange for removed rust.

## How it works

The numbers match the steps of the diagram above.
Each step is a class in [steps.py](src/image_cleaner/steps.py), and the pipeline is the list of steps built by `build_pipeline` in [pipeline.py](src/image_cleaner/pipeline.py).
A step that is turned off in the settings is left out of that list.

1. **Paper** (`FlattenPaper`): a local maximum filter estimates the paper colour at each pixel. Dividing by it flattens yellowing, stains and folds.
2. **Thresholds** (`SplitDarkness`): a three-class Otsu split of the page's darkness separates paper, show-through and ink.
3. **Recto ink** (`KeepRectoInk`): pixels darker than the ink threshold are seeds. Kept ink grows from them, a few pixels at most, into fainter pixels. Show-through is faint and blurred, so it rarely reaches the ink threshold and is dropped. The faint ends of recto strokes touch dark parts, so they are kept.
4. **Ruled lines** (`RemoveRuledLines`): long, thin horizontal runs are removed where no thicker stroke covers them.
5. **Rust** (`RemoveRust`): reddish areas are measured one at a time, and those whose median redness (Lab a*) is that of rust are removed. Reddish-brown ink is much less red. Black ink crossing a stain is not reddish, so it is kept.
6. **Specks** (`RemoveSpecks`): tiny components are removed. Kept pixels keep their gray level; everything else becomes white.

## Known limitations

- Ink written over a rust stain takes on the rust colour and is removed with it.
- Torn edges and the dark border of the paper can remain as short strokes.
- A fold crease can remain as a short line.

## Development

```sh
pipenv install --dev
pipenv shell
pytest
```

The tests use synthetic pages whose true recto is known. They check that recto ink is kept and that show-through and rust are removed.

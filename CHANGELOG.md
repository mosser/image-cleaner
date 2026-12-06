# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `image-cleaner run`: cleans a flat folder of scans, keeping only the recto
  text as grayscale ink on white. Removes verso show-through, rust stains from
  staples, faint ruled lines, paper colour and specks.
- Restartable batch processing: running the same command again skips finished
  pages and retries failed ones. Input files are never modified and output
  files are never replaced. Pages are cleaned in parallel (`--jobs`).
- A `.json` record per page (source checksum, settings, metrics), and flags on
  pages that need review; `image-cleaner report` lists them.
- Settings in a TOML file (`--config`); `image-cleaner settings` prints the
  defaults. An output folder refuses a run with different settings.
- A side-by-side image of the original, the pixel classes and the output is
  kept for every page flagged for review, and `image-cleaner report` gives its
  path; `--debug` keeps one for every page.

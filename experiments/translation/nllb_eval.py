"""Test harness: how well does NLLB-200 translate Azerbaijani, by script?

    flores     score translation routes on FLORES-200 devtest sentences
    translate  translate a text file, one sentence per line

Routes scored by `flores` (references: the English and French FLORES text):

    azb_Arab        South Azerbaijani, native Arabic script (FLORES text)
    azj_Latn        North (Caucasus) Azerbaijani, Latin script (FLORES text)
    azj_as_Arab     the North Azerbaijani text converted to Arabic script by
                    rules, then given to NLLB as South Azerbaijani: a rough
                    stand-in for Caucasus Azerbaijani written in Arabic script
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import sacrebleu
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from latin_to_arabic import convert as latin_to_arabic

HERE = Path(__file__).resolve().parent
FLORES = HERE / "data" / "flores200_dataset" / "devtest"
RESULTS = HERE / "results"
DEFAULT_MODEL = "facebook/nllb-200-distilled-600M"


def device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


class Translator:
    def __init__(self, model_name: str, beams: int = 4, batch_size: int = 16):
        self.name = model_name
        self.device = device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device).eval()
        self.model.generation_config.max_length = None  # max_new_tokens bounds the output
        self.beams = beams
        self.batch_size = batch_size

    @torch.inference_mode()
    def translate(self, sentences: list[str], src: str, tgt: str) -> list[str]:
        self.tokenizer.src_lang = src
        target_id = self.tokenizer.convert_tokens_to_ids(tgt)
        out: list[str] = []
        for start in range(0, len(sentences), self.batch_size):
            batch = sentences[start:start + self.batch_size]
            encoded = self.tokenizer(batch, return_tensors="pt", padding=True,
                                     truncation=True, max_length=512).to(self.device)
            generated = self.model.generate(**encoded, forced_bos_token_id=target_id,
                                            num_beams=self.beams, max_new_tokens=256)
            out.extend(self.tokenizer.batch_decode(generated, skip_special_tokens=True))
        return out


def read_lines(path: Path, n: int | None = None) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return lines[:n] if n else lines


def to_arabic(sentences: list[str]) -> list[str]:
    return [latin_to_arabic(s) for s in sentences]


def cmd_flores(args: argparse.Namespace) -> int:
    if not FLORES.is_dir():
        print(f"FLORES-200 not found in {FLORES}; see README.md", file=sys.stderr)
        return 2
    n = args.n
    north = read_lines(FLORES / "azj_Latn.devtest", n)
    routes = {
        "azb_Arab": ("azb_Arab", read_lines(FLORES / "azb_Arab.devtest", n)),
        "azj_Latn": ("azj_Latn", north),
        "azj_as_Arab": ("azb_Arab", to_arabic(north)),
    }
    refs = {t: read_lines(FLORES / f"{t}.devtest", n) for t in args.targets}

    rows = []
    for model_name in args.models:
        started = time.monotonic()
        translator = Translator(model_name, beams=args.beams)
        print(f"{model_name} on {translator.device}, {len(north)} sentences", flush=True)
        folder = RESULTS / model_name.split("/")[-1] / f"n{n}"
        folder.mkdir(parents=True, exist_ok=True)
        for route, (src, sentences) in routes.items():
            (folder / f"{route}.source.txt").write_text("\n".join(sentences) + "\n", encoding="utf-8")
            for tgt in args.targets:
                hyp = translator.translate(sentences, src, tgt)
                (folder / f"{route}-{tgt}.txt").write_text("\n".join(hyp) + "\n", encoding="utf-8")
                chrf = sacrebleu.corpus_chrf(hyp, [refs[tgt]], word_order=2).score
                bleu = sacrebleu.corpus_bleu(hyp, [refs[tgt]]).score
                rows.append((model_name, route, src, tgt, round(chrf, 1), round(bleu, 1)))
                print(f"  {route:12s} {src} -> {tgt}: chrF++ {chrf:5.1f}  BLEU {bleu:5.1f}", flush=True)
        print(f"  ({time.monotonic() - started:.0f} s)", flush=True)

    for model_name in args.models:
        folder = RESULTS / model_name.split("/")[-1] / f"n{n}"
        with open(folder / "scores.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["model", "route", "nllb_source_code", "target", "chrf++", "bleu"])
            writer.writerows(r for r in rows if r[0] == model_name)
    return 0


def cmd_translate(args: argparse.Namespace) -> int:
    sentences = [s for s in read_lines(args.input) if s.strip()]
    if args.latin_to_arabic:
        sentences = to_arabic(sentences)
    translator = Translator(args.model, beams=args.beams)
    for tgt in args.targets:
        for source, hyp in zip(sentences, translator.translate(sentences, args.src, tgt)):
            print(f"[{tgt}] {source}\n        {hyp}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    flores = sub.add_parser("flores", help="score the routes on FLORES-200 devtest")
    flores.add_argument("--n", type=int, default=200, help="number of sentences (devtest has 1012)")
    flores.add_argument("--models", nargs="+", default=[DEFAULT_MODEL])
    flores.add_argument("--targets", nargs="+", default=["eng_Latn", "fra_Latn"])
    flores.add_argument("--beams", type=int, default=4)
    flores.set_defaults(handler=cmd_flores)

    tr = sub.add_parser("translate", help="translate a file, one sentence per line")
    tr.add_argument("input", type=Path)
    tr.add_argument("--src", default="azb_Arab", help="NLLB source code (azb_Arab, azj_Latn)")
    tr.add_argument("--targets", nargs="+", default=["eng_Latn", "fra_Latn"])
    tr.add_argument("--model", default=DEFAULT_MODEL)
    tr.add_argument("--beams", type=int, default=4)
    tr.add_argument("--latin-to-arabic", action="store_true",
                    help="convert Latin-script input to Arabic script first")
    tr.set_defaults(handler=cmd_translate)

    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())

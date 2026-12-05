# Translation experiment: NLLB-200 on Azerbaijani

Question: once the letters are transcribed, can the open NLLB-200 translation
model translate them, and should the Arabic-script text be converted to Latin
script first?

This folder is separate from `image-cleaner`, with its own pinned `Pipfile`:
PyTorch and transformers weigh several gigabytes and the cleaner does not need them.

## Set up

```sh
cd experiments/translation
pipenv install
mkdir -p data
curl -o data/flores200_dataset.tar.gz https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz
tar -xzf data/flores200_dataset.tar.gz -C data
```

The models download from Hugging Face on first use (2.5 GB for the 600M model, 5.5 GB for 1.3B).
NLLB weights are licensed CC-BY-NC 4.0 (non-commercial); FLORES-200 is CC-BY-SA 4.0.

## Run

```sh
# score the three routes on the first 200 FLORES-200 devtest sentences
pipenv run python nllb_eval.py flores --n 200 --models facebook/nllb-200-distilled-600M

# translate your own file, one sentence per line
pipenv run python nllb_eval.py translate lines.txt --src azb_Arab --targets fra_Latn eng_Latn
pipenv run python nllb_eval.py translate lines.txt --src azj_Latn
```

Outputs go to `results/<model>/n<N>/`: the source text and the translation of each route, and `scores.csv`.

## Routes

| Route | Input given to NLLB |
|---|---|
| `azj_Latn` | North (Caucasus) Azerbaijani in Latin script: what a perfect Arabic-to-Latin conversion would produce |
| `azj_as_Arab` | the same North Azerbaijani text converted to Arabic script by [latin_to_arabic.py](latin_to_arabic.py), given as South Azerbaijani (`azb_Arab`): a rough stand-in for Caucasus Azerbaijani written in Arabic script |
| `azb_Arab` | South Azerbaijani in its own Arabic script (FLORES text) |

The South and North FLORES sentences are separate translations of the same English text, so the `azb_Arab` route is a different text, not the same one in another script.

## Results

First 200 FLORES-200 devtest sentences, run on 2026-12-05 (Apple M5 Pro, MPS backend, 4 beams).
chrF++ from 0 to 100, higher is better; BLEU in brackets.

| Input | 600M → English | 600M → French | 1.3B → English | 1.3B → French |
|---|---|---|---|---|
| `azj_Latn`: North, Latin script | **52.3** (24.5) | **48.3** (21.4) | **53.9** (26.6) | **51.1** (25.6) |
| `azj_as_Arab`: North, converted to Arabic script | 38.2 (10.6) | 36.1 (10.0) | 43.4 (16.2) | 41.3 (15.8) |
| `azb_Arab`: South, native Arabic script | 33.7 (8.8) | 32.7 (11.1) | 38.7 (14.8) | 36.3 (13.8) |

Each route takes 1 to 2 minutes per target language for 200 sentences.

What this shows:

- **Latin-script input translates far better**: 10 to 15 chrF++ points ahead of Arabic-script input, with either model.
  Converting the transcribed letters to Latin script before translating is worth it, if the conversion is accurate.
- **The larger model helps the Arabic-script routes most** (+4 to +5 points), but does not close the gap.
- **Even the best route only gets the gist.** For example, it turned "he is skeptical about whether diabetes can be cured" into "he believes that diabetes can be cured".
  Arabic-script input yields invented content on names and technical words.
  Translations are drafts for a reader of Azerbaijani to check, not finished text.

Limits of this test:

- FLORES is modern news and encyclopedia text; the letters are a century old, with personal vocabulary and old spelling.
- The converted route uses modern rule-based spelling, not the pre-1929 spelling.
- A real measure needs a few dozen transcribed lines from the letters with a reference translation:
  put them in a file, one per line, and run `translate` on them.

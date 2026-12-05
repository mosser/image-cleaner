"""Rough rule-based conversion of Latin-script Azerbaijani to Arabic script.

Only for the experiment: it turns North (Caucasus) Azerbaijani sentences into
an approximation of Azerbaijani written in Arabic script. The rules follow the
ones used by azturk-translit (https://github.com/aangouti/azturk-translit,
MIT), which are based on the 2001 Tehran orthography seminar:

- each consonant maps to one letter (loanwords keep their etymological
  spelling in real texts; that is not modelled);
- `ə` is written only at the start of a word (ا) or at its end (ه), and left
  out inside a word, as short vowels often are in Arabic script;
- other vowels get a carrier alif (ا) at the start of a word.

Real pre-1929 texts spell words differently, so results on converted text are
an indication, not a measurement of how NLLB reads the archive's letters.
"""

from __future__ import annotations

CONSONANTS = {
    "b": "ب", "c": "ج", "p": "پ", "ç": "چ", "j": "ژ", "x": "خ", "ş": "ش",
    "d": "د", "r": "ر", "f": "ف", "q": "ق", "l": "ل", "v": "و", "g": "گ",
    "ğ": "غ", "k": "ک", "y": "ی", "m": "م", "n": "ن", "z": "ز", "s": "س",
    "t": "ت", "h": "ه",
}

# vowel -> (at the start of a word, elsewhere)
VOWELS = {
    "a": ("آ", "ا"),
    "e": ("ائ", "ئ"),
    "i": ("ای", "ی"),
    "ı": ("ای", "ی"),
    "o": ("او", "و"),
    "u": ("او", "و"),
    "ö": ("اؤ", "ؤ"),
    "ü": ("اۆ", "ۆ"),
}


def lower(text: str) -> str:
    """Lower-case with the Azerbaijani dotted and dotless I."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def convert_word(word: str) -> str:
    letters = [i for i, ch in enumerate(word) if ch.isalpha()]
    if not letters:
        return word
    first, last = letters[0], letters[-1]
    out = []
    for i, ch in enumerate(word):
        if ch == "ə":
            if i == first:
                out.append("ا")
            elif i == last:
                out.append("ه")
        elif ch in VOWELS:
            out.append(VOWELS[ch][0 if i == first else 1])
        else:
            out.append(CONSONANTS.get(ch, ch))
    return "".join(out)


def convert(text: str) -> str:
    return " ".join(convert_word(w) for w in lower(text).split())

"""
codeswitch_label.py
--------------------
Heuristic lexicon-based code-switch (CS) detector for AfriSenti tweets.

AfriSenti tweets are already anonymised by the dataset authors
(@mentions -> "@user", URLs removed; see the HuggingFace dataset card for
masakhane/afrisenti / HausaNLP/AfriSenti-Twitter). This module tokenises the
remaining text, strips Twitter-specific tokens (mentions, hashtags, emoji,
pure punctuation/numbers), and classifies each remaining word by lexicon
membership. A tweet-level label is then assigned:

  - "monolingual_L1" : only target-language (Twi/Pidgin) tokens found
  - "monolingual_en" : only English tokens found
  - "code_switched"  : tokens from BOTH the target language and English
                        (or, for Pidgin, Pidgin markers + another Nigerian
                        language) found in the same tweet
  - "unclassified"   : too few recognised tokens to make a reliable call
                        (excluded from the monolingual-vs-CS comparison,
                        but kept in the CSV for transparency)

This is a heuristic, not a gold annotation. See README.md and the project
report ("Solution and Evaluation" -> Limitations, and "Ethical Analysis")
for a discussion of the biases this introduces (e.g. slang/creative
spelling not in the seed lexicons will be under-detected).
"""
import argparse
import re
import string
from dataclasses import dataclass

import pandas as pd

from lexicons import TWI_SEED, PIDGIN_MARKERS, OTHER_NG_LANG_MARKERS, ENGLISH_SEED

TOKEN_RE = re.compile(r"[^\s]+")
MIN_RECOGNISED_TOKENS = 2  # below this, label as "unclassified"


def clean_tokens(text: str):
    """Tokenise on whitespace, drop mentions/hashtags/URLs/pure punctuation
    and numbers, lower-case, and strip surrounding punctuation."""
    tokens = []
    for raw in TOKEN_RE.findall(str(text)):
        if raw.startswith("@user") or raw.startswith("@") or raw.startswith("#"):
            continue
        if raw.startswith("http"):
            continue
        tok = raw.strip(string.punctuation + "“”‘’…").lower()
        if not tok:
            continue
        if tok.isdigit():
            continue
        tokens.append(tok)
    return tokens


@dataclass
class CSResult:
    label: str
    n_l1: int
    n_en: int
    n_other_ng: int
    n_recognised: int
    n_total_tokens: int


def label_tweet(text: str, language: str) -> CSResult:
    """language: 'twi' or 'pcm'."""
    tokens = clean_tokens(text)
    n_total = len(tokens)

    if language == "twi":
        l1_hits = sum(1 for t in tokens if t in TWI_SEED)
        en_hits = sum(1 for t in tokens if t in ENGLISH_SEED)
        other_hits = 0
        n_recognised = l1_hits + en_hits
        if n_recognised < MIN_RECOGNISED_TOKENS:
            label = "unclassified"
        elif l1_hits > 0 and en_hits > 0:
            label = "code_switched"
        elif l1_hits > 0:
            label = "monolingual_L1"
        else:
            label = "monolingual_en"
        return CSResult(label, l1_hits, en_hits, other_hits, n_recognised, n_total)

    elif language == "pcm":
        # Pidgin is English-lexified, so we combine two independent signals:
        # (1) Pidgin markers mixed with formal/standard English tokens, and
        # (2) Pidgin markers mixed with another Nigerian language.
        pcm_hits = sum(1 for t in tokens if t in PIDGIN_MARKERS)
        en_hits = sum(1 for t in tokens if t in ENGLISH_SEED)
        other_hits = sum(1 for t in tokens if t in OTHER_NG_LANG_MARKERS)
        n_recognised = pcm_hits + en_hits + other_hits
        if n_recognised < MIN_RECOGNISED_TOKENS:
            label = "unclassified"
        elif pcm_hits > 0 and (en_hits > 0 or other_hits > 0):
            label = "code_switched"
        elif pcm_hits > 0:
            label = "monolingual_L1"
        elif en_hits > 0:
            label = "monolingual_en"
        else:
            label = "unclassified"
        return CSResult(label, pcm_hits, en_hits, other_hits, n_recognised, n_total)

    else:
        raise ValueError(f"Unsupported language code: {language}")


def label_dataframe(df: pd.DataFrame, language: str, text_col: str = "tweet") -> pd.DataFrame:
    results = df[text_col].apply(lambda t: label_tweet(t, language))
    df = df.copy()
    df["cs_label"] = [r.label for r in results]
    df["n_l1_tokens"] = [r.n_l1 for r in results]
    df["n_en_tokens"] = [r.n_en for r in results]
    df["n_other_ng_tokens"] = [r.n_other_ng for r in results]
    df["n_recognised_tokens"] = [r.n_recognised for r in results]
    df["n_total_tokens"] = [r.n_total_tokens for r in results]
    return df


def main():
    ap = argparse.ArgumentParser(description="Label a CSV of tweets with code-switch heuristic.")
    ap.add_argument("--input_csv", required=True)
    ap.add_argument("--output_csv", required=True)
    ap.add_argument("--language", required=True, choices=["twi", "pcm"])
    ap.add_argument("--text_col", default="tweet")
    args = ap.parse_args()

    df = pd.read_csv(args.input_csv)
    labelled = label_dataframe(df, args.language, args.text_col)
    labelled.to_csv(args.output_csv, index=False)

    print(f"Labelled {len(labelled)} rows for language='{args.language}'.")
    print(labelled["cs_label"].value_counts(normalize=True).mul(100).round(1).astype(str) + "%")


if __name__ == "__main__":
    main()

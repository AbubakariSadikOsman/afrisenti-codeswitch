"""
augment.py
----------
Implements the two "fix" strategies proposed for the performance gap between
monolingual and code-switched AfriSenti examples (see report, Solution and
Evaluation section):

1. `lexical_replacement` (default): synthetic code-switch data augmentation.
   For tweets the heuristic labeller classified as monolingual, we randomly
   replace a fraction of tokens that have a known translation equivalent in
   the paired EN<->L1 dictionaries below with that equivalent, producing a
   synthetic code-switched training example. The synthetic example is ADDED
   to the training set (not a replacement for the original), following the
   lexical-replacement code-switch generation approach used in the
   code-switching MT/ASR augmentation literature (e.g. Hussein et al., 2022,
   "Investigating Lexical Replacements for Arabic-English Code-Switched Data
   Augmentation", arXiv:2205.12649; Kirtane et al., Findings of EMNLP 2023,
   "Data Augmentation Techniques for Machine Translation of Code-Switched
   Texts").

2. `lang_tag`: a lightweight preprocessing normalisation. Every tweet in the
   training set (monolingual and code-switched alike) is passed through the
   same lexicon voting used for CS labelling, and inline language tags
   (<L1> / <EN>) are inserted at each point the dominant recognised language
   of the token stream changes. The idea is to give the encoder an explicit,
   cheap signal about *where* switches happen, instead of relying purely on
   the subword tokenizer to infer it.

Both strategies operate only on the TRAIN split; validation/test stay
untouched so evaluation remains on real (non-synthetic) data.

Usage:
    python src/augment.py --language twi --strategy lexical_replacement
    python src/augment.py --language pcm --strategy lang_tag
"""
import argparse
import random
import re
import string

import pandas as pd

from lexicons import TWI_SEED, PIDGIN_MARKERS, ENGLISH_SEED

random.seed(42)

# ---------------------------------------------------------------------------
# Small paired (translation-equivalent) dictionaries used for lexical
# replacement. Kept intentionally small and high-confidence rather than
# exhaustive -- see lexicons.py docstring for the same caveat.
# ---------------------------------------------------------------------------
EN_TO_TWI = {
    "i": "me", "you": "wo", "we": "yɛn", "thanks": "medaase",
    "thank": "medaase", "please": "mepawokyɛw", "good": "papa",
    "bad": "bɔne", "love": "ɔdɔ", "money": "sika", "why": "adɛn",
    "where": "ɛhe", "today": "ɛnnɛ", "tomorrow": "ɔkyena", "yes": "aane",
    "no": "daabi", "god": "nyame", "work": "adwuma", "problem": "ɔhaw",
    "family": "abusua", "again": "bio", "little": "kakra",
    "welcome": "akwaaba", "truth": "nokware",
}
TWI_TO_EN = {v: k for k, v in EN_TO_TWI.items()}

EN_TO_PIDGIN = {
    "please": "abeg", "trouble": "wahala", "problem": "wahala",
    "what": "wetin", "know": "sabi", "go": "waka", "gossip": "gist",
    "angry": "vex", "child": "pikin", "leave": "comot", "eat": "chop",
    "also": "sef", "friend": "bros", "nonsense": "yawa",
    "foreigner": "oyibo", "drama": "palava", "showoff": "shakara",
}
PIDGIN_TO_EN = {v: k for k, v in EN_TO_PIDGIN.items()}

TOKEN_RE = re.compile(r"[^\s]+")


def tokenize_keep_punct(text: str):
    return TOKEN_RE.findall(str(text))


def strip_punct(tok: str) -> str:
    return tok.strip(string.punctuation + "“”‘’…").lower()


# ---------------------------------------------------------------------------
# Strategy 1: lexical replacement synthetic augmentation
# ---------------------------------------------------------------------------
def synthesize_code_switched(text: str, language: str, replace_prob: float = 0.5):
    """Randomly swap eligible tokens with their translation equivalent.
    Returns None if no eligible tokens were found (nothing to swap)."""
    pair_dict_l1_to_en = TWI_TO_EN if language == "twi" else PIDGIN_TO_EN
    pair_dict_en_to_l1 = EN_TO_TWI if language == "twi" else EN_TO_PIDGIN

    tokens = tokenize_keep_punct(text)
    new_tokens = []
    swapped_any = False
    for tok in tokens:
        core = strip_punct(tok)
        replacement = None
        if core in pair_dict_en_to_l1 and random.random() < replace_prob:
            replacement = pair_dict_en_to_l1[core]
        elif core in pair_dict_l1_to_en and random.random() < replace_prob:
            replacement = pair_dict_l1_to_en[core]

        if replacement is not None:
            new_tokens.append(replacement)
            swapped_any = True
        else:
            new_tokens.append(tok)

    if not swapped_any:
        return None
    return " ".join(new_tokens)


def augment_lexical_replacement(df: pd.DataFrame, language: str, aug_fraction: float,
                                 replace_prob: float) -> pd.DataFrame:
    eligible = df[df["cs_label"].isin(["monolingual_L1", "monolingual_en"])].copy()
    n_to_augment = int(len(eligible) * aug_fraction)
    sample = eligible.sample(n=min(n_to_augment, len(eligible)), random_state=42)

    synthetic_rows = []
    for _, row in sample.iterrows():
        synth_text = synthesize_code_switched(row["tweet"], language, replace_prob)
        if synth_text is None:
            continue
        new_row = row.to_dict()
        new_row["tweet"] = synth_text
        new_row["cs_label"] = "synthetic_code_switched"
        # The original n_l1_tokens/n_en_tokens/etc. counts (from codeswitch_label.py)
        # describe the pre-swap text and are no longer accurate after substitution;
        # drop them here rather than leave stale numbers in the augmented CSV.
        for stale_col in ("n_l1_tokens", "n_en_tokens", "n_other_ng_tokens",
                           "n_recognised_tokens", "n_total_tokens"):
            new_row.pop(stale_col, None)
        synthetic_rows.append(new_row)

    synth_df = pd.DataFrame(synthetic_rows)
    print(f"Generated {len(synth_df)} synthetic code-switched examples "
          f"from {len(sample)} candidate monolingual tweets.")
    return pd.concat([df, synth_df], ignore_index=True)


# ---------------------------------------------------------------------------
# Strategy 2: inline language-tag preprocessing
# ---------------------------------------------------------------------------
def tag_language_switches(text: str, language: str) -> str:
    l1_set = TWI_SEED if language == "twi" else PIDGIN_MARKERS
    tokens = tokenize_keep_punct(text)

    tagged = []
    prev_tag = None
    for tok in tokens:
        core = strip_punct(tok)
        if core in l1_set:
            cur_tag = "L1"
        elif core in ENGLISH_SEED:
            cur_tag = "EN"
        else:
            cur_tag = prev_tag  # unknown token: inherit previous tag, no new marker

        if cur_tag is not None and cur_tag != prev_tag:
            tagged.append(f"<{cur_tag}>")
            prev_tag = cur_tag
        tagged.append(tok)
    return " ".join(tagged)


def augment_lang_tag(df: pd.DataFrame, language: str) -> pd.DataFrame:
    df = df.copy()
    df["tweet"] = df["tweet"].apply(lambda t: tag_language_switches(t, language))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--language", required=True, choices=["twi", "pcm"])
    ap.add_argument("--strategy", required=True, choices=["lexical_replacement", "lang_tag"])
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--aug_fraction", type=float, default=0.5,
                     help="Fraction of monolingual train tweets to synthesize CS copies for.")
    ap.add_argument("--replace_prob", type=float, default=0.5,
                     help="Per-eligible-token probability of substitution.")
    args = ap.parse_args()

    train_csv = f"{args.data_dir}/{args.language}_train.csv"
    df = pd.read_csv(train_csv)

    if args.strategy == "lexical_replacement":
        out_df = augment_lexical_replacement(df, args.language, args.aug_fraction, args.replace_prob)
        out_path = f"{args.data_dir}/{args.language}_train_augmented_lexrep.csv"
    else:
        out_df = augment_lang_tag(df, args.language)
        out_path = f"{args.data_dir}/{args.language}_train_augmented_langtag.csv"

    out_df.to_csv(out_path, index=False)
    print(f"Wrote {len(out_df)} rows to {out_path} (original train had {len(df)} rows).")


if __name__ == "__main__":
    main()

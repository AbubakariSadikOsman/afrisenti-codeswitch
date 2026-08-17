"""
lexicons.py
-----------
Seed lexicons used by `codeswitch_label.py` to heuristically flag whether a
tweet is monolingual or code-switched.

IMPORTANT / LIMITATION (see report, Solution & Evaluation + Ethical
Analysis sections): AfriSenti (Muhammad et al., 2023, arXiv:2302.08956) does
NOT ship gold code-switching labels. There is also no mature, well-supported
word-level language-identification (LID) tool for Twi or Nigerian Pidgin
(standard tools such as fastText lid176 or langid.py either omit these
languages or perform poorly on noisy Twitter text). We therefore build small,
hand-curated *seed* lexicons and use lexicon-membership voting as a
transparent, reproducible proxy for code-switch detection.

These lists are NOT exhaustive dictionaries. They are deliberately kept to a
comparable order of magnitude across languages (a few dozen to ~150 entries
each) so that lexicon *size* does not itself bias which language a token gets
assigned to. For a production system, replace these with:
  - Twi:    GhanaNLP's Akan/Twi lexical resources (https://ghananlp.org) or a
            frequency list derived from the JW300 / Twi-2-ENG parallel corpus.
  - Pidgin: The NaijaSenti (Muhammad et al., 2022, arXiv:2201.08277) lexicon
            work and/or a Nigerian Pidgin dictionary such as Naijalingo.
  - English: NLTK's `stopwords`/`words` corpora, or a frequency list from a
            large English corpus.

All lexicon entries are lower-cased single tokens (after stripping
punctuation) so lookups are simple set-membership checks.
"""

# ---------------------------------------------------------------------------
# Twi (Akan) seed lexicon: pronouns, conjunctions/discourse particles, and
# high-frequency content words. Compiled from general Akan/Twi linguistic
# knowledge for use as a class-project seed list (see limitation note above).
# ---------------------------------------------------------------------------
TWI_SEED = {
    # pronouns / determiners
    "me", "wo", "ɔno", "ono", "yɛn", "yen", "mo", "wɔn", "won", "ne", "no",
    "ɛno", "eno", "obiaa", "biribiara",
    # conjunctions / discourse particles
    "na", "sɛ", "se", "wɔ", "wo", "enti", "nanso", "anaa", "ɛnna", "enna",
    "nso", "koraa", "paa", "oo", "yoo", "ampa", "daabi", "aane",
    # common verbs
    "yɛ", "ye", "kɔ", "ko", "aba", "bra", "tɔ", "to", "didi", "nom", "da",
    "kɔsukuu", "atɔ",
    # common nouns / content words
    "papa", "bɔne", "bone", "anigye", "anigyeɛ", "abusua", "sika", "adɛn",
    "aden", "ɛhe", "ehe", "afe", "ɔdɔ", "odo", "nyame", "onyame", "ahotɔ",
    "ahoto", "adwuma", "ɔhaw", "ohaw", "nokware", "akwaaba", "medaase",
    "mepawokyɛw", "mepawokyew", "ɛte", "ete", "seesei", "ɛnnɛ", "enne",
    "ɔkyena", "okyena", "akyiri", "kane", "bio", "kakra", "pii", "dodo",
    "fɛfɛ", "fefe", "dɔfo", "dofo", "agoo", "chaley", "akoa", "abrofo",
}

# ---------------------------------------------------------------------------
# Nigerian Pidgin (pcm) markers: tokens that are distinctive of Pidgin and
# not standard/formal English spelling, drawn from general knowledge of
# Nigerian Pidgin usage on social media (cf. Muhammad et al., 2022 NaijaSenti;
# "Semantic Enrichment of Nigerian Pidgin English", Ogueji, 2020).
# ---------------------------------------------------------------------------
PIDGIN_MARKERS = {
    "abeg", "wahala", "dey", "wetin", "abi", "sabi", "waka", "yarn", "sha",
    "dem", "oga", "kolo", "japa", "gbege", "wan", "dis", "dat", "na",
    "comot", "chop", "yawa", "jare", "oyibo", "palava", "shakara", "gist",
    "vex", "ehen", "kpai", "omo", "sef", "naso", "dodo", "akara", "area",
    "gbagaun", "tank", "ginger", "waffle", "bros", "biko", "wetindey",
    "nawa", "kwanu", "shine", "shey", "sabi", "dashing", "shele", "loud",
    "pikin", "sabi", "kperikpe", "gan", "sote", "waoh", "abegi",
}

# ---------------------------------------------------------------------------
# A small set of loanwords from other Nigerian languages (Yoruba/Igbo/Hausa)
# that occasionally surface in Pidgin tweets. Presence of these ALONGSIDE
# formal English is treated as a second, independent code-switch signal.
# ---------------------------------------------------------------------------
OTHER_NG_LANG_MARKERS = {
    "oya", "egbon", "biko", "nna", "sannu", "yaya", "kai", "wahala",
    "chai", "abeg", "every", "ehn", "walahi",
}

# ---------------------------------------------------------------------------
# English seed lexicon: common function words + frequent content words.
# Deliberately capped to a comparable size to TWI_SEED / PIDGIN_MARKERS so
# that lexicon-size imbalance does not itself drive the code-switch verdict.
# ---------------------------------------------------------------------------
ENGLISH_SEED = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "am",
    "and", "or", "but", "if", "so", "because", "when", "where", "why",
    "how", "what", "who", "which", "you", "i", "we", "they", "he", "she",
    "it", "this", "that", "these", "those", "my", "your", "our", "their",
    "his", "her", "its", "good", "bad", "love", "hate", "happy", "sad",
    "thank", "thanks", "please", "today", "tomorrow", "yesterday", "work",
    "money", "family", "friend", "government", "people", "country", "life",
    "time", "day", "year", "know", "think", "feel", "want", "need", "go",
    "going", "come", "see", "say", "said", "tell", "make", "made", "get",
    "got", "give", "take", "look", "use", "find", "well", "also", "very",
    "really", "just", "more", "most", "some", "all", "any", "no", "not",
    "never", "always", "will", "can", "could", "would", "should", "have",
    "has", "had", "do", "does", "did", "not", "yes", "okay", "ok", "great",
    "amazing", "terrible", "wonderful", "beautiful", "president", "election",
    "vote", "market", "school", "church", "god", "lord", "world", "news",
    "video", "photo", "watch", "listen", "read", "write", "buy", "sell",
    "price", "free", "new", "old", "big", "small", "high", "low",
}

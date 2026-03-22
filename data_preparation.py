"""
data/data_preparation.py

Loads raw data from raw_data_path and applies a configurable cleaning pipeline.

Pipeline order:
    1.  Load file from disk (csv / parquet / json / jsonl)
    2.  Generate month column from date column (optional)
    3.  Lowercase
    4.  Expand contractions  ('s → is, 're → are, etc.)
    5.  Remove common phrases  (from config list)
    6.  Remove special characters and numbers
    7.  Remove extra spaces
    8.  Remove NLTK stopwords  (uses osds_nltk_data_root)
    9.  Remove custom stopwords  (from config list)
    10. Remove unwanted n-grams  (trigrams first, then bigrams)
    11. Remove consecutive duplicate tokens
    12. Drop empty rows
"""

import re
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ── Contraction map ───────────────────────────────────────────────────

CONTRACTIONS = {
    "'s": " is", "'re": " are", "'ve": " have", "'ll": " will",
    "'d": " would", "'m": " am", "n't": " not", "'t": " not",
    "won't": "will not", "can't": "cannot", "cannot": "cannot",
    "it's": "it is", "i'm": "i am", "you're": "you are",
    "they're": "they are", "we're": "we are", "he's": "he is",
    "she's": "she is", "that's": "that is", "there's": "there is",
    "what's": "what is", "let's": "let us",
}


# ── Config ────────────────────────────────────────────────────────────

@dataclass
class PreprocessConfig:
    raw_data_path:                str  = ""
    file_format:                  str  = "csv"
    text_column:                  str  = "text"
    output_column:                str  = "clean_text"
    date_column:                  str  = "call_date"
    date_format:                  str  = "%Y-%m-%d"
    generate_month_column:        bool = True
    month_column:                 str  = "call_month"
    osds_nltk_data_root:          str  = ""
    # preprocessing toggles
    lowercase:                    bool = True
    expand_contractions:          bool = True
    remove_special_chars:         bool = True
    remove_numbers:               bool = True
    remove_extra_spaces:          bool = True
    # phrase / stopword / ngram removal
    remove_common_phrases_enabled:      bool = True
    common_phrases:               List[str] = field(default_factory=list)
    remove_stopwords_enabled:           bool = True
    remove_custom_stopwords_enabled:    bool = True
    custom_stopwords:             List[str] = field(default_factory=list)
    remove_ngrams_enabled:              bool = True
    unwanted_trigrams:            List[List[str]] = field(default_factory=list)
    unwanted_bigrams:             List[List[str]] = field(default_factory=list)
    remove_consecutive_duplicates:      bool = True
    drop_empty_rows:                    bool = True


def _build_config(cfg_dict: dict) -> PreprocessConfig:
    """Flatten nested config dict into PreprocessConfig dataclass."""
    prep = cfg_dict.copy()
    preprocessing = prep.pop("preprocessing", {})
    common_cfg    = prep.pop("remove_common_phrases", {})
    sw_cfg        = prep.pop("remove_stopwords", {})
    csw_cfg       = prep.pop("remove_custom_stopwords", {})
    ng_cfg        = prep.pop("remove_ngrams", {})

    return PreprocessConfig(
        raw_data_path                   = prep.get("raw_data_path", ""),
        file_format                     = prep.get("file_format", "csv"),
        text_column                     = prep.get("text_column", "text"),
        output_column                   = prep.get("output_column", "clean_text"),
        date_column                     = prep.get("date_column", "call_date"),
        date_format                     = prep.get("date_format", "%Y-%m-%d"),
        generate_month_column           = prep.get("generate_month_column", True),
        month_column                    = prep.get("month_column", "call_month"),
        osds_nltk_data_root             = prep.get("osds_nltk_data_root", ""),
        lowercase                       = preprocessing.get("lowercase", True),
        expand_contractions             = preprocessing.get("expand_contractions", True),
        remove_special_chars            = preprocessing.get("remove_special_chars", True),
        remove_numbers                  = preprocessing.get("remove_numbers", True),
        remove_extra_spaces             = preprocessing.get("remove_extra_spaces", True),
        remove_common_phrases_enabled   = common_cfg.get("enabled", True),
        common_phrases                  = common_cfg.get("phrases", []),
        remove_stopwords_enabled        = sw_cfg.get("enabled", True),
        remove_custom_stopwords_enabled = csw_cfg.get("enabled", True),
        custom_stopwords                = csw_cfg.get("words", []),
        remove_ngrams_enabled           = ng_cfg.get("enabled", True),
        unwanted_trigrams               = ng_cfg.get("unwanted_trigrams", []),
        unwanted_bigrams                = ng_cfg.get("unwanted_bigrams", []),
        remove_consecutive_duplicates   = prep.get("remove_consecutive_duplicates", True),
        drop_empty_rows                 = prep.get("drop_empty_rows", True),
    )


# ── Main class ────────────────────────────────────────────────────────

class DataPreparation:
    """
    Loads raw data from disk and applies the full cleaning pipeline.

    Usage:
        prep     = DataPreparation.from_config(loader.data_preparation)
        clean_df = prep.run()
    """

    def __init__(self, config: Optional[PreprocessConfig] = None):
        self.config = config or PreprocessConfig()
        self._stopwords = None

    @classmethod
    def from_config(cls, cfg_dict: dict) -> "DataPreparation":
        return cls(config=_build_config(cfg_dict))

    # ── Public entry point ────────────────────────────────────────────

    def run(self) -> pd.DataFrame:
        df = self._load()
        df = self._add_month_column(df)
        df = self._apply_cleaning(df)
        return df

    # ── Loading ───────────────────────────────────────────────────────

    def _load(self) -> pd.DataFrame:
        cfg  = self.config
        path = Path(cfg.raw_data_path)
        if not path.exists():
            raise FileNotFoundError(
                f"[DataPreparation] raw_data_path not found: '{path}'\n"
                f"  → Update data_preparation.raw_data_path in config.json"
            )
        logger.info(f"[DataPreparation] Loading '{cfg.file_format}' from: {path}")
        loaders = {
            "csv":    lambda: pd.read_csv(path),
            "parquet":lambda: pd.read_parquet(path),
            "json":   lambda: pd.read_json(path),
            "jsonl":  lambda: pd.read_json(path, lines=True),
        }
        if cfg.file_format not in loaders:
            raise ValueError(f"Unsupported file_format: '{cfg.file_format}'")
        df = loaders[cfg.file_format]()
        logger.info(f"[DataPreparation] Loaded {len(df)} rows, {len(df.columns)} columns.")
        if cfg.text_column not in df.columns:
            raise ValueError(
                f"[DataPreparation] text_column '{cfg.text_column}' not found. "
                f"Available: {list(df.columns)}"
            )
        return df

    # ── Month column generation ───────────────────────────────────────

    def _add_month_column(self, df: pd.DataFrame) -> pd.DataFrame:
        cfg = self.config
        if not cfg.generate_month_column:
            return df
        if cfg.date_column not in df.columns:
            logger.warning(f"[DataPreparation] date_column '{cfg.date_column}' not found — skipping month generation.")
            return df
        df = df.copy()
        df[cfg.date_column] = pd.to_datetime(df[cfg.date_column], format=cfg.date_format, errors="coerce")
        df[cfg.month_column] = df[cfg.date_column].dt.month
        logger.info(f"[DataPreparation] Generated month column '{cfg.month_column}'.")
        return df

    # ── Cleaning pipeline ─────────────────────────────────────────────

    def _apply_cleaning(self, df: pd.DataFrame) -> pd.DataFrame:
        cfg = self.config
        logger.info(f"[DataPreparation] Cleaning '{cfg.text_column}' → '{cfg.output_column}'")
        df = df.copy()
        df[cfg.output_column] = df[cfg.text_column].astype(str).apply(self._clean_text)
        before = len(df)
        if cfg.drop_empty_rows:
            df = df[df[cfg.output_column].str.strip().str.len() > 0].reset_index(drop=True)
            dropped = before - len(df)
            if dropped:
                logger.warning(f"[DataPreparation] Dropped {dropped} empty rows after cleaning.")
        logger.info(f"[DataPreparation] Done — {len(df)} rows remaining.")
        return df

    def _clean_text(self, text: str) -> str:
        cfg = self.config

        # 1. Lowercase
        if cfg.lowercase:
            text = text.lower()

        # 2. Expand contractions
        if cfg.expand_contractions:
            text = self._expand_contractions(text)

        # 3. Remove URLs (before HTML/special char removal)
        text = re.sub(r"http\S+|www\.\S+", " ", text)

        # 4. Remove HTML tags
        text = re.sub(r"<[^>]+>", " ", text)

        # 5. Remove common phrases
        if cfg.remove_common_phrases_enabled:
            text = self._remove_common_phrases(text)

        # 6. Remove special characters
        if cfg.remove_special_chars:
            text = re.sub(r"[^a-z0-9\s]", " ", text)

        # 7. Remove numbers
        if cfg.remove_numbers:
            text = re.sub(r"\b\d+\b", " ", text)

        # 6. Remove extra spaces (first pass — before token ops)
        text = re.sub(r"\s+", " ", text).strip()

        # 7. Remove NLTK stopwords
        if cfg.remove_stopwords_enabled:
            text = self._remove_stopwords(text)

        # 8. Remove custom stopwords
        if cfg.remove_custom_stopwords_enabled and cfg.custom_stopwords:
            text = self._remove_custom_stopwords(text)

        # 9. Remove unwanted n-grams (trigrams first, then bigrams)
        if cfg.remove_ngrams_enabled:
            text = self._remove_ngrams(text)

        # 10. Remove consecutive duplicate tokens
        if cfg.remove_consecutive_duplicates:
            text = self._remove_consecutive_duplicates(text)

        # 11. Final whitespace collapse
        text = re.sub(r"\s+", " ", text).strip()

        return text

    # ── Individual cleaning methods ───────────────────────────────────

    def _expand_contractions(self, text: str) -> str:
        for contraction, expansion in CONTRACTIONS.items():
            text = text.replace(contraction, expansion)
        return text

    def _remove_common_phrases(self, text: str) -> str:
        for phrase in self.config.common_phrases:
            text = text.replace(phrase.lower(), " ")
        return text

    def _remove_stopwords(self, text: str) -> str:
        if self._stopwords is None:
            self._stopwords = self._load_nltk_stopwords()
        tokens = text.split()
        return " ".join(t for t in tokens if t not in self._stopwords)

    def _load_nltk_stopwords(self) -> set:
        try:
            import nltk
            nltk_root = self.config.osds_nltk_data_root
            if nltk_root:
                nltk.data.path.insert(0, nltk_root)
            from nltk.corpus import stopwords
            sw = set(stopwords.words("english"))
            logger.info(f"[DataPreparation] Loaded {len(sw)} NLTK stopwords.")
            return sw
        except Exception as e:
            logger.warning(f"[DataPreparation] NLTK stopwords unavailable: {e} — skipping.")
            return set()

    def _remove_custom_stopwords(self, text: str) -> str:
        custom = set(w.lower() for w in self.config.custom_stopwords)
        tokens = text.split()
        return " ".join(t for t in tokens if t not in custom)

    def _remove_ngrams(self, text: str) -> str:
        tokens = text.split()

        # Remove trigrams first
        for trigram in self.config.unwanted_trigrams:
            tg = [t.lower() for t in trigram]
            result = []
            i = 0
            while i < len(tokens):
                if i <= len(tokens) - 3 and tokens[i:i+3] == tg:
                    i += 3
                else:
                    result.append(tokens[i])
                    i += 1
            tokens = result

        # Remove bigrams
        for bigram in self.config.unwanted_bigrams:
            bg = [b.lower() for b in bigram]
            result = []
            i = 0
            while i < len(tokens):
                if i <= len(tokens) - 2 and tokens[i:i+2] == bg:
                    i += 2
                else:
                    result.append(tokens[i])
                    i += 1
            tokens = result

        return " ".join(tokens)

    def _remove_consecutive_duplicates(self, text: str) -> str:
        tokens = text.split()
        if not tokens:
            return text
        result = [tokens[0]]
        for token in tokens[1:]:
            if token != result[-1]:
                result.append(token)
        return " ".join(result)

    # ── Summary ───────────────────────────────────────────────────────

    def summary(self, df: pd.DataFrame):
        col = self.config.output_column
        logger.info(f"[DataPreparation] Source      : {self.config.raw_data_path}")
        logger.info(f"[DataPreparation] Rows loaded  : {len(df)}")
        logger.info(f"[DataPreparation] Avg length   : {df[col].str.len().mean():.1f} chars")
        logger.info(f"[DataPreparation] Empty rows   : {(df[col].str.strip().str.len() == 0).sum()}")
        print(f"\n  [DataPreparation Summary]")
        print(f"  Source          : {self.config.raw_data_path}")
        print(f"  Rows            : {len(df)}")
        print(f"  Output column   : '{col}'")
        print(f"  Avg text length : {df[col].str.len().mean():.1f} chars")
        if self.config.generate_month_column and self.config.month_column in df.columns:
            print(f"  Month column    : '{self.config.month_column}' ({df[self.config.month_column].nunique()} unique months)")
        print(f"\n  Sample (first 3 rows):")
        for i, row in df[[col]].head(3).iterrows():
            print(f"    [{i}] {str(row[col])[:90]}")

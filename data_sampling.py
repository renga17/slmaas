"""
data/data_sampling.py

Three split strategies, all with class balance reporting:

    random  — stratified shuffle, then cutoff-based slice
    date    — sort chronologically, then cutoff-based slice
    month   — assign splits by month numbers defined in config
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class SamplingConfig:
    strategy:            str   = "random"
    train_cutoff:        float = 0.70
    val_cutoff:          float = 0.85
    oot_cutoff:          float = 1.0
    label_column:        str   = "label"
    date_column:         str   = "call_date"
    date_format:         str   = "%Y-%m-%d"
    month_column:        str   = "call_month"
    month_splits:        dict  = field(default_factory=lambda: {
                                    "train": [1,2,3,4,5,6,7,8],
                                    "val":   [9,10],
                                    "oot":   [11,12]
                                })
    random_seed:         int   = 42
    check_class_balance: bool  = True
    min_class_ratio:     float = 0.10


class DataSampling:
    """
    Usage:
        sampler = DataSampling.from_config(loader.data_sampling, loader.task)
        splits  = sampler.run(clean_df)
        # returns {"train": df, "val": df, "oot": df}
    """

    def __init__(self, config: Optional[SamplingConfig] = None, task_type: str = "binary"):
        self.config    = config or SamplingConfig()
        self.task_type = task_type

    @classmethod
    def from_config(cls, sampling_dict: dict, task_dict: dict) -> "DataSampling":
        cfg = SamplingConfig(
            strategy            = sampling_dict.get("strategy", "random"),
            train_cutoff        = sampling_dict.get("train_cutoff", 0.70),
            val_cutoff          = sampling_dict.get("val_cutoff", 0.85),
            oot_cutoff          = sampling_dict.get("oot_cutoff", 1.0),
            label_column        = task_dict.get("label_column", "label"),
            date_column         = sampling_dict.get("date_column", "call_date"),
            date_format         = sampling_dict.get("date_format", "%Y-%m-%d"),
            month_column        = sampling_dict.get("month_column", "call_month"),
            month_splits        = sampling_dict.get("month_splits", {
                                    "train": [1,2,3,4,5,6,7,8],
                                    "val":   [9,10],
                                    "oot":   [11,12]
                                }),
            random_seed         = sampling_dict.get("random_seed", 42),
            check_class_balance = sampling_dict.get("check_class_balance", True),
            min_class_ratio     = sampling_dict.get("min_class_ratio", 0.10),
        )
        return cls(config=cfg, task_type=task_dict.get("type", "binary"))

    # ── Public entry point ────────────────────────────────────────────

    def run(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        cfg = self.config
        self._validate(df)

        logger.info(
            f"[DataSampling] Strategy='{cfg.strategy}' | Rows={len(df)} | "
            f"Task='{self.task_type}'"
        )

        if cfg.strategy == "random":
            splits = self._random_split(df)
        elif cfg.strategy == "date":
            splits = self._date_split(df)
        elif cfg.strategy == "month":
            splits = self._month_split(df)
        else:
            raise ValueError(f"Unknown strategy: '{cfg.strategy}'")

        if cfg.check_class_balance:
            self._class_balance_report(splits)

        self._summary(splits)
        return splits

    # ── Validation ────────────────────────────────────────────────────

    def _validate(self, df: pd.DataFrame):
        cfg = self.config
        if cfg.label_column not in df.columns:
            raise ValueError(f"Label column '{cfg.label_column}' not found. Available: {list(df.columns)}")

        if self.task_type == "binary":
            unique = sorted(df[cfg.label_column].dropna().unique())
            if len(unique) != 2:
                raise ValueError(f"Binary task expects 2 classes, found {len(unique)}: {unique}")

        if cfg.strategy == "date" and cfg.date_column not in df.columns:
            raise ValueError(f"Date column '{cfg.date_column}' not found for date strategy.")

        if cfg.strategy == "month":
            if cfg.month_column not in df.columns:
                raise ValueError(
                    f"Month column '{cfg.month_column}' not found. "
                    f"Enable generate_month_column in data_preparation config."
                )
            all_months   = set(df[cfg.month_column].dropna().unique())
            config_months = set(
                cfg.month_splits.get("train", []) +
                cfg.month_splits.get("val", []) +
                cfg.month_splits.get("oot", [])
            )
            unmapped = all_months - config_months
            if unmapped:
                logger.warning(f"[DataSampling] Months {unmapped} in data are not assigned to any split — they will be excluded.")

    # ── Strategy 1: Random stratified ────────────────────────────────

    def _random_split(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        cfg = self.config
        train_frames, val_frames, oot_frames = [], [], []

        for _, group in df.groupby(cfg.label_column):
            group   = group.sample(frac=1, random_state=cfg.random_seed).reset_index(drop=True)
            n       = len(group)
            i_train = int(n * cfg.train_cutoff)
            i_val   = int(n * cfg.val_cutoff)
            train_frames.append(group.iloc[:i_train])
            val_frames.append(group.iloc[i_train:i_val])
            oot_frames.append(group.iloc[i_val:])

        return {
            "train": pd.concat(train_frames).sample(frac=1, random_state=cfg.random_seed).reset_index(drop=True),
            "val":   pd.concat(val_frames).sample(frac=1, random_state=cfg.random_seed).reset_index(drop=True),
            "oot":   pd.concat(oot_frames).sample(frac=1, random_state=cfg.random_seed).reset_index(drop=True),
        }

    # ── Strategy 2: Date-based chronological ─────────────────────────

    def _date_split(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        cfg = self.config
        df  = df.copy()
        df[cfg.date_column] = pd.to_datetime(df[cfg.date_column], format=cfg.date_format, errors="coerce")

        null_dates = df[cfg.date_column].isna().sum()
        if null_dates:
            logger.warning(f"[DataSampling] Dropping {null_dates} rows with unparseable dates.")
            df = df.dropna(subset=[cfg.date_column]).reset_index(drop=True)

        df = df.sort_values(cfg.date_column).reset_index(drop=True)
        n       = len(df)
        i_train = int(n * cfg.train_cutoff)
        i_val   = int(n * cfg.val_cutoff)

        train_df = df.iloc[:i_train].reset_index(drop=True)
        val_df   = df.iloc[i_train:i_val].reset_index(drop=True)
        oot_df   = df.iloc[i_val:].reset_index(drop=True)

        for name, split in [("train", train_df), ("val", val_df), ("oot", oot_df)]:
            if len(split):
                logger.info(
                    f"[DataSampling] {name} date range: "
                    f"{split[cfg.date_column].min().date()} → "
                    f"{split[cfg.date_column].max().date()}"
                )

        return {"train": train_df, "val": val_df, "oot": oot_df}

    # ── Strategy 3: Month-based ───────────────────────────────────────

    def _month_split(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        cfg          = self.config
        month_splits = cfg.month_splits

        splits = {}
        for split_name in ["train", "val", "oot"]:
            months = month_splits.get(split_name, [])
            split_df = df[df[cfg.month_column].isin(months)].reset_index(drop=True)
            splits[split_name] = split_df
            logger.info(
                f"[DataSampling] {split_name}: months {months} → {len(split_df)} rows"
            )

        return splits

    # ── Class balance report ──────────────────────────────────────────

    def _class_balance_report(self, splits: Dict[str, pd.DataFrame]):
        cfg       = self.config
        label_col = cfg.label_column

        if self.task_type == "binary":
            self._binary_balance_report(splits, label_col)
        else:
            self._multiclass_balance_report(splits, label_col)

    def _binary_balance_report(self, splits, label_col):
        cfg = self.config
        print(f"\n  [Class Balance Report — Binary]  label='{label_col}'")
        print(f"  {'Split':<8} {'Total':>7} {'Class 0':>10} {'Class 1':>10} "
              f"{'Ratio 0':>9} {'Ratio 1':>9}  {'Status':>12}")
        print(f"  {'-'*72}")

        for split_name, df in splits.items():
            counts  = df[label_col].value_counts().to_dict()
            c0      = counts.get(0, 0)
            c1      = counts.get(1, 0)
            total   = c0 + c1
            r0      = c0 / total if total else 0.0
            r1      = c1 / total if total else 0.0
            minority = min(r0, r1)
            status  = "⚠  IMBALANCED" if minority < cfg.min_class_ratio else "✓  OK"
            if minority < cfg.min_class_ratio:
                logger.warning(f"[DataSampling] '{split_name}' is imbalanced — minority ratio={minority:.2%}")
            print(f"  {split_name:<8} {total:>7} {c0:>10} {c1:>10} "
                  f"{r0:>8.1%} {r1:>8.1%}  {status:>12}")
        print()

    def _multiclass_balance_report(self, splits, label_col):
        cfg = self.config
        print(f"\n  [Class Balance Report — Multiclass]  label='{label_col}'")

        all_classes = sorted(set(
            cls for df in splits.values()
            for cls in df[label_col].dropna().unique()
        ))

        header = f"  {'Split':<8} {'Total':>7}  " + "  ".join(f"Cls {c}" for c in all_classes)
        print(header)
        print(f"  {'-'*80}")

        for split_name, df in splits.items():
            counts = df[label_col].value_counts().to_dict()
            total  = len(df)
            row    = f"  {split_name:<8} {total:>7}  "
            row   += "  ".join(
                f"{counts.get(c,0):>5}({counts.get(c,0)/total*100 if total else 0:.0f}%)"
                for c in all_classes
            )
            # Imbalance check — flag if any class < min_class_ratio
            ratios   = [counts.get(c, 0) / total if total else 0 for c in all_classes]
            minority = min(ratios) if ratios else 0
            status   = "  ⚠ IMBALANCED" if minority < cfg.min_class_ratio else "  ✓ OK"
            print(row + status)
        print()

    # ── Summary ───────────────────────────────────────────────────────

    def _summary(self, splits: Dict[str, pd.DataFrame]):
        cfg   = self.config
        total = sum(len(v) for v in splits.values())
        print(f"  [DataSampling Summary]  strategy='{cfg.strategy}'")
        for name, df in splits.items():
            pct = len(df) / total * 100 if total else 0
            print(f"  {name:<8}: {len(df):>6} rows  ({pct:.1f}%)")
        print()

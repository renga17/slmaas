"""
evaluation/model_evaluator.py

Handles both binary and multiclass evaluation.
Binary   : Accuracy, F1, Precision, Recall, ROC-AUC, Confusion Matrix
Multiclass: Accuracy, weighted/macro F1, per-class report, Confusion Matrix
"""

import logging
from typing import Dict, List

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
    classification_report,
)
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer,
    DataCollatorWithPadding, Trainer, TrainingArguments,
)

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Usage:
        evaluator = ModelEvaluator(eval_cfg, training_cfg, task_cfg)
        result    = evaluator.run(training_result, splits)
        best      = ModelEvaluator.select_best(all_results, primary_metric="f1")
    """

    def __init__(self, eval_cfg: dict, training_cfg: dict, task_cfg: dict):
        self.cfg       = eval_cfg
        self.train_cfg = training_cfg
        self.task_type = task_cfg.get("type", "binary")
        self.avg       = eval_cfg.get("average", "binary") if self.task_type == "binary" else eval_cfg.get("average", "weighted")

    def run(self, training_result, splits: Dict[str, pd.DataFrame]) -> Dict:
        model_id   = training_result.model_id
        model_name = training_result.model_name
        model_dir  = training_result.model_dir

        logger.info(f"\n[Evaluator] Evaluating: {model_name} ({model_id})")

        tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)
        model     = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)

        split_results = {}
        for split_name in self.cfg.get("splits", ["train", "val", "oot"]):
            if split_name not in splits:
                logger.warning(f"[Evaluator] Split '{split_name}' not found — skipping.")
                continue
            logger.info(f"[Evaluator] Running on '{split_name}'...")
            split_results[split_name] = self._evaluate_split(model, tokenizer, splits[split_name], split_name)

        result = {
            "model_id":           model_id,
            "model_name":         model_name,
            "model_dir":          model_dir,
            "hyperparameters":    getattr(training_result, "hyperparameters", {}),
            "train_time_seconds": training_result.train_time_seconds,
            "split_results":      split_results,
            "primary_metric_val": split_results.get("val", {}).get(self.cfg.get("primary_metric", "f1"), 0.0),
        }

        self._print_report(result)
        return result

    def _evaluate_split(self, model, tokenizer, df: pd.DataFrame, split_name: str) -> Dict:
        text_col  = self.train_cfg.get("text_column",  "clean_text")
        label_col = self.train_cfg.get("label_column", "label")

        ds = Dataset.from_pandas(
            df[[text_col, label_col]].rename(columns={label_col: "labels"}).reset_index(drop=True)
        )

        def tokenize_fn(batch):
            return tokenizer(
                batch[text_col], truncation=True, padding="max_length",
                max_length=self.train_cfg.get("max_length", 128),
            )

        ds = ds.map(tokenize_fn, batched=True)
        ds = ds.remove_columns([text_col])
        ds.set_format("torch")

        trainer = Trainer(
            model         = model,
            args          = TrainingArguments(
                output_dir                 = "/tmp/eval_tmp",
                per_device_eval_batch_size = self.train_cfg.get("per_device_eval_batch_size", 32),
                report_to                  = "none",
            ),
            data_collator = DataCollatorWithPadding(tokenizer),
        )

        output  = trainer.predict(ds)
        logits  = output.predictions
        labels  = output.label_ids
        preds   = np.argmax(logits, axis=-1)
        probs   = self._softmax(logits)

        if self.task_type == "binary":
            metrics = self._binary_metrics(labels, preds, probs)
        else:
            metrics = self._multiclass_metrics(labels, preds, probs)

        if self.cfg.get("compute_confusion_matrix", True):
            cm = confusion_matrix(labels, preds)
            metrics["confusion_matrix"] = cm.tolist()
            self._print_confusion_matrix(cm, split_name)

        return metrics

    # ── Binary metrics ────────────────────────────────────────────────

    def _binary_metrics(self, labels, preds, probs) -> Dict:
        wanted = self.cfg.get("metrics", ["accuracy","f1","precision","recall","roc_auc"])
        result = {}
        if "accuracy"  in wanted: result["accuracy"]  = round(float(accuracy_score(labels, preds)), 4)
        if "f1"        in wanted: result["f1"]        = round(float(f1_score(labels, preds, average="binary", zero_division=0)), 4)
        if "precision" in wanted: result["precision"] = round(float(precision_score(labels, preds, average="binary", zero_division=0)), 4)
        if "recall"    in wanted: result["recall"]    = round(float(recall_score(labels, preds, average="binary", zero_division=0)), 4)
        if "roc_auc"   in wanted:
            try:    result["roc_auc"] = round(float(roc_auc_score(labels, probs[:, 1])), 4)
            except Exception as e: logger.warning(f"[Evaluator] ROC-AUC skipped: {e}")
        return result

    # ── Multiclass metrics ────────────────────────────────────────────

    def _multiclass_metrics(self, labels, preds, probs) -> Dict:
        avg    = self.avg
        result = {
            "accuracy":           round(float(accuracy_score(labels, preds)), 4),
            "f1_weighted":        round(float(f1_score(labels, preds, average="weighted", zero_division=0)), 4),
            "f1_macro":           round(float(f1_score(labels, preds, average="macro",    zero_division=0)), 4),
            "precision_weighted": round(float(precision_score(labels, preds, average="weighted", zero_division=0)), 4),
            "recall_weighted":    round(float(recall_score(labels, preds, average="weighted",    zero_division=0)), 4),
        }
        # Per-class report
        report = classification_report(labels, preds, output_dict=True, zero_division=0)
        result["per_class"] = {
            str(k): {
                "precision": round(v["precision"], 4),
                "recall":    round(v["recall"],    4),
                "f1":        round(v["f1-score"],  4),
                "support":   int(v["support"]),
            }
            for k, v in report.items() if str(k).isdigit()
        }
        # ROC-AUC (OVR for multiclass)
        try:
            result["roc_auc_ovr"] = round(float(roc_auc_score(
                labels, probs, multi_class="ovr", average="weighted"
            )), 4)
        except Exception as e:
            logger.warning(f"[Evaluator] ROC-AUC OVR skipped: {e}")
        return result

    # ── Model selection ───────────────────────────────────────────────

    @staticmethod
    def select_best(all_results: List[Dict], primary_metric: str = "f1", split: str = "val") -> Dict:
        if not all_results:
            raise ValueError("No evaluation results to select from.")

        def score(r):
            sm = r["split_results"].get(split, {})
            # Handle both "f1" (binary) and "f1_weighted" (multiclass) gracefully
            return sm.get(primary_metric, sm.get("f1_weighted", sm.get("f1", 0.0)))

        ranked = sorted(all_results, key=score, reverse=True)
        best   = ranked[0]

        print(f"\n  {'─'*60}")
        print(f"  Model Selection — metric: '{primary_metric}' on '{split}' split")
        print(f"  {'─'*60}")
        print(f"  {'Rank':<6} {'Model':<35} {primary_metric.upper():>8}")
        print(f"  {'─'*60}")
        for i, r in enumerate(ranked, 1):
            marker = "  ◀ BEST" if i == 1 else ""
            print(f"  {i:<6} {r['model_name']:<35} {score(r):>8.4f}{marker}")
        print(f"  {'─'*60}\n")

        return best

    # ── Reporting ─────────────────────────────────────────────────────

    def _print_report(self, result: Dict):
        print(f"\n  [Evaluation Report] — {result['model_name']}")
        if self.task_type == "binary":
            print(f"  {'Split':<8} {'Acc':>8} {'F1':>8} {'Prec':>8} {'Recall':>8} {'ROC-AUC':>9}")
            print(f"  {'─'*55}")
            for sn, m in result["split_results"].items():
                print(f"  {sn:<8} {m.get('accuracy',0):>8.4f} {m.get('f1',0):>8.4f} "
                      f"{m.get('precision',0):>8.4f} {m.get('recall',0):>8.4f} {m.get('roc_auc',0):>9.4f}")
        else:
            print(f"  {'Split':<8} {'Acc':>8} {'F1-W':>8} {'F1-M':>8} {'ROC-AUC-OVR':>13}")
            print(f"  {'─'*55}")
            for sn, m in result["split_results"].items():
                print(f"  {sn:<8} {m.get('accuracy',0):>8.4f} {m.get('f1_weighted',0):>8.4f} "
                      f"{m.get('f1_macro',0):>8.4f} {m.get('roc_auc_ovr',0):>13.4f}")
        print()

    def _print_confusion_matrix(self, cm, split_name: str):
        print(f"\n  Confusion Matrix [{split_name}]")
        n = cm.shape[0]
        header = "  " + " " * 14 + "  ".join(f"Pred {i}" for i in range(n))
        print(header)
        for i, row in enumerate(cm):
            print(f"  Actual {i:<6}  " + "  ".join(f"{v:>7}" for v in row))

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        exp = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        return exp / exp.sum(axis=-1, keepdims=True)

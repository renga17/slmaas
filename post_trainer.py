"""
post_training/post_trainer.py
Knowledge Distillation + Dynamic Quantization. Both toggled via config flags.
"""

import logging
import os
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer,
    DataCollatorWithPadding, Trainer, TrainingArguments,
)

logger = logging.getLogger(__name__)


class PostTrainer:
    def __init__(self, post_cfg: dict, training_cfg: dict, task_cfg: dict, output_dir: str = "./outputs"):
        self.distil_cfg = post_cfg.get("distillation", {})
        self.quant_cfg  = post_cfg.get("quantization", {})
        self.train_cfg  = training_cfg
        self.task_cfg   = task_cfg
        self.output_dir = Path(output_dir)

    def run_distillation(self, best_result: Dict, train_df, val_df) -> Dict:
        if not self.distil_cfg.get("enabled", False):
            logger.info("[Distillation] Disabled — skipping.")
            return {"enabled": False}

        teacher_dir       = best_result["model_dir"]
        student_path      = self.distil_cfg["student_model_path"]
        temperature       = self.distil_cfg.get("temperature", 4.0)
        alpha             = self.distil_cfg.get("alpha", 0.7)
        save_dir          = self.output_dir / "distilled_model"

        logger.info(f"[Distillation] Teacher: {teacher_dir}  Student: {student_path}")

        teacher_tok   = AutoTokenizer.from_pretrained(teacher_dir, use_fast=True, local_files_only=True)
        teacher_model = AutoModelForSequenceClassification.from_pretrained(teacher_dir, local_files_only=True)
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad = False

        num_labels   = teacher_model.config.num_labels
        student_tok  = AutoTokenizer.from_pretrained(student_path, use_fast=True, local_files_only=True)
        student_model = AutoModelForSequenceClassification.from_pretrained(
            student_path, num_labels=num_labels,
            ignore_mismatched_sizes=True, local_files_only=True,
        )

        train_ds = self._tokenize(train_df, student_tok)
        val_ds   = self._tokenize(val_df,   student_tok)

        distil_trainer = DistillationTrainer(
            teacher_model=teacher_model, temperature=temperature, alpha=alpha,
            model=student_model, args=self._distil_args(save_dir),
            train_dataset=train_ds, eval_dataset=val_ds,
            tokenizer=student_tok, data_collator=DataCollatorWithPadding(student_tok),
            compute_metrics=self._compute_metrics,
        )

        start   = time.time()
        output  = distil_trainer.train()
        elapsed = round(time.time() - start, 2)

        best_dir = str(save_dir / "best_model")
        distil_trainer.save_model(best_dir)
        student_tok.save_pretrained(best_dir)
        logger.info(f"[Distillation] Done in {elapsed}s → {best_dir}")

        return {"enabled": True, "student_model_dir": best_dir, "train_time_seconds": elapsed, "train_metrics": output.metrics}

    def run_quantization(self, model_dir: str) -> Dict:
        if not self.quant_cfg.get("enabled", False):
            logger.info("[Quantization] Disabled — skipping.")
            return {"enabled": False}

        dtype    = torch.qint8 if self.quant_cfg.get("dtype", "qint8") == "qint8" else torch.float16
        save_dir = self.output_dir / "quantized_model"
        os.makedirs(save_dir, exist_ok=True)

        tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)
        model     = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
        model.eval()

        orig_mb  = self._size_mb(model)
        quant    = torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=dtype)
        quant_mb = self._size_mb(quant)
        red      = round((1 - quant_mb / orig_mb) * 100, 1)

        torch.save(quant.state_dict(), save_dir / "quantized_weights.pt")
        tokenizer.save_pretrained(str(save_dir))
        model.config.save_pretrained(str(save_dir))

        logger.info(f"[Quantization] {orig_mb:.1f}MB → {quant_mb:.1f}MB ({red}% reduction) → {save_dir}")
        print(f"\n  [Quantization] Original: {orig_mb:.1f}MB  Quantized: {quant_mb:.1f}MB  Reduction: {red}%")

        return {"enabled": True, "quantized_model_dir": str(save_dir), "original_size_mb": orig_mb,
                "quantized_size_mb": quant_mb, "size_reduction_pct": red}

    def _tokenize(self, df, tokenizer) -> Dataset:
        text_col  = self.train_cfg.get("text_column",  "clean_text")
        label_col = self.train_cfg.get("label_column", "label")
        ds = Dataset.from_pandas(
            df[[text_col, label_col]].rename(columns={label_col: "labels"}).reset_index(drop=True)
        )
        max_len = self.distil_cfg.get("max_length", 128)
        def tok_fn(batch):
            return tokenizer(batch[text_col], truncation=True, padding="max_length", max_length=max_len)
        ds = ds.map(tok_fn, batched=True)
        ds = ds.remove_columns([text_col])
        ds.set_format("torch")
        return ds

    def _distil_args(self, save_dir: Path) -> TrainingArguments:
        cfg = self.distil_cfg
        return TrainingArguments(
            output_dir=str(save_dir / "checkpoints"),
            num_train_epochs=cfg.get("num_train_epochs", 3),
            learning_rate=cfg.get("learning_rate", 2e-5),
            per_device_train_batch_size=cfg.get("per_device_train_batch_size", 32),
            per_device_eval_batch_size=cfg.get("per_device_train_batch_size", 32),
            save_strategy="epoch", evaluation_strategy="epoch",
            load_best_model_at_end=True, metric_for_best_model="f1",
            greater_is_better=True, save_total_limit=2, report_to="none",
            seed=self.train_cfg.get("seed", 42),
        )

    @staticmethod
    def _compute_metrics(eval_pred):
        from sklearn.metrics import f1_score, accuracy_score
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"f1": float(f1_score(labels, preds, average="weighted", zero_division=0)),
                "accuracy": float(accuracy_score(labels, preds))}

    @staticmethod
    def _size_mb(model): return sum(p.numel()*p.element_size() for p in model.parameters()) / (1024**2)


class DistillationTrainer(Trainer):
    def __init__(self, teacher_model, temperature, alpha, **kwargs):
        super().__init__(**kwargs)
        self.teacher     = teacher_model
        self.temperature = temperature
        self.alpha       = alpha

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels          = inputs.pop("labels")
        student_outputs = model(**inputs)
        student_logits  = student_outputs.logits
        with torch.no_grad():
            teacher_logits = self.teacher(**inputs).logits
        T         = self.temperature
        soft_s    = nn.functional.log_softmax(student_logits / T, dim=-1)
        soft_t    = nn.functional.softmax(teacher_logits   / T, dim=-1)
        soft_loss = nn.functional.kl_div(soft_s, soft_t, reduction="batchmean") * (T**2)
        hard_loss = nn.functional.cross_entropy(student_logits, labels)
        loss      = self.alpha * soft_loss + (1.0 - self.alpha) * hard_loss
        return (loss, student_outputs) if return_outputs else loss

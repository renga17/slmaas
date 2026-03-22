"""
training/model_trainer.py

Supports:
  - 7 model architectures: TinyBERT, BERT-base, DistilBERT, RoBERTa-base,
    RoBERTa-large, ELECTRA-base, ELECTRA-large
  - Binary and multiclass classification
  - 3 hyperparameter tuning modes: default / custom / range (grid search)
  - Layer freezing: all layers or partial (freeze up to layer N)
  - PEFT / LoRA fine-tuning
"""

import itertools
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

logger = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    model_id:           str
    model_name:         str
    model_dir:          str
    tokenizer_dir:      str
    train_time_seconds: float
    train_metrics:      Dict
    hyperparameters:    Dict


class ModelTrainer:
    """
    Usage:
        trainer = ModelTrainer(training_cfg, ht_cfg, peft_cfg, task_cfg, output_dir)
        results = trainer.run_all(enabled_models, splits)
        # Returns list of TrainingResult — one per model (or per HP combo in range mode)
    """

    def __init__(
        self,
        training_cfg: dict,
        ht_cfg:       dict,
        peft_cfg:     dict,
        task_cfg:     dict,
        output_dir:   str = "./outputs",
    ):
        self.cfg        = training_cfg
        self.ht_cfg     = ht_cfg
        self.peft_cfg   = peft_cfg
        self.task_cfg   = task_cfg
        self.output_dir = Path(output_dir)
        self.num_labels = task_cfg.get("num_labels", 2)
        self.task_type  = task_cfg.get("type", "binary")

    # ── Public entry ──────────────────────────────────────────────────

    def run_all(
        self,
        enabled_models: List[dict],
        splits: Dict[str, "pd.DataFrame"],
    ) -> List[TrainingResult]:
        results = []
        for model_cfg in enabled_models:
            hp_list = self._resolve_hyperparameters(model_cfg)
            for i, hp in enumerate(hp_list):
                run_id   = f"{model_cfg['id']}_run{i+1}" if len(hp_list) > 1 else model_cfg["id"]
                save_dir = self.output_dir / run_id
                result   = self._train_one(model_cfg, splits, hp, run_id, save_dir)
                results.append(result)
        return results

    # ── Hyperparameter resolution ─────────────────────────────────────

    def _resolve_hyperparameters(self, model_cfg: dict) -> List[dict]:
        mode      = self.ht_cfg.get("mode", "default")
        model_hp  = model_cfg.get("hyperparameters", {})

        if mode == "default":
            return [model_hp]

        elif mode == "custom":
            custom = self.ht_cfg.get("custom", {})
            merged = {**model_hp, **custom}
            return [merged]

        elif mode == "range":
            ranges = self.ht_cfg.get("range", {})
            if not ranges:
                logger.warning("[Trainer] range mode set but no ranges defined — using default HP.")
                return [model_hp]
            keys   = list(ranges.keys())
            combos = list(itertools.product(*[ranges[k] for k in keys]))
            hp_list = []
            for combo in combos:
                hp = {**model_hp, **dict(zip(keys, combo))}
                hp_list.append(hp)
            logger.info(f"[Trainer] Range mode — {len(hp_list)} HP combinations for '{model_cfg['id']}'")
            return hp_list

        return [model_hp]

    # ── Single training run ───────────────────────────────────────────

    def _train_one(
        self,
        model_cfg: dict,
        splits:    Dict,
        hp:        dict,
        run_id:    str,
        save_dir:  Path,
    ) -> TrainingResult:
        set_seed(self.cfg.get("seed", 42))

        model_name = model_cfg["name"]
        model_path = model_cfg["model_path"]
        arch       = model_cfg.get("architecture", "bert")

        logger.info(f"\n{'='*60}")
        logger.info(f"[Trainer] Run ID     : {run_id}")
        logger.info(f"[Trainer] Model      : {model_name}")
        logger.info(f"[Trainer] Local path : {model_path}")
        logger.info(f"[Trainer] Task       : {self.task_type} ({self.num_labels} labels)")
        logger.info(f"[Trainer] HP mode    : {self.ht_cfg.get('mode','default')}")
        logger.info(f"{'='*60}")

        label_map = {str(i): i for i in range(self.num_labels)}
        id2label  = {i: str(i) for i in range(self.num_labels)}

        tokenizer = self._load_tokenizer(model_path)
        model     = self._load_model(model_path, label_map, id2label)

        # Apply layer freezing
        self._apply_freeze(model, model_cfg, arch)

        # Apply LoRA / PEFT
        if self.peft_cfg.get("enabled", False):
            model = self._apply_lora(model, arch)

        train_ds = self._tokenize(splits["train"], tokenizer)
        val_ds   = self._tokenize(splits["val"],   tokenizer)

        trainer = Trainer(
            model           = model,
            args            = self._build_args(hp, save_dir),
            train_dataset   = train_ds,
            eval_dataset    = val_ds,
            tokenizer       = tokenizer,
            data_collator   = DataCollatorWithPadding(tokenizer),
            compute_metrics = self._make_compute_metrics(),
            callbacks       = [EarlyStoppingCallback(
                early_stopping_patience=hp.get("early_stopping_patience", 3)
            )],
        )

        start        = time.time()
        train_output = trainer.train()
        elapsed      = round(time.time() - start, 2)

        best_dir = str(save_dir / "best_model")
        trainer.save_model(best_dir)
        tokenizer.save_pretrained(best_dir)

        logger.info(f"[Trainer] {run_id} done in {elapsed}s → {best_dir}")

        return TrainingResult(
            model_id           = run_id,
            model_name         = f"{model_name}",
            model_dir          = best_dir,
            tokenizer_dir      = best_dir,
            train_time_seconds = elapsed,
            train_metrics      = train_output.metrics,
            hyperparameters    = hp,
        )

    # ── Loading ───────────────────────────────────────────────────────

    def _load_tokenizer(self, model_path: str):
        logger.info(f"[Trainer] Loading tokenizer from: {model_path}")
        return AutoTokenizer.from_pretrained(model_path, use_fast=True, local_files_only=True)

    def _load_model(self, model_path: str, label_map: dict, id2label: dict):
        logger.info(f"[Trainer] Loading model from: {model_path}")
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            num_labels              = self.num_labels,
            id2label                = id2label,
            label2id                = label_map,
            ignore_mismatched_sizes = True,
            local_files_only        = True,
        )
        total     = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"[Trainer] Parameters — total: {total:,}  trainable: {trainable:,}")
        return model

    # ── Layer freezing ────────────────────────────────────────────────

    def _apply_freeze(self, model, model_cfg: dict, arch: str):
        freeze_cfg = model_cfg.get("freeze_layers", {})
        if not freeze_cfg.get("enabled", False):
            return

        mode = freeze_cfg.get("mode", "partial")

        if mode == "all":
            # Freeze everything except classification head
            for name, param in model.named_parameters():
                if "classifier" not in name and "pooler" not in name:
                    param.requires_grad = False
            logger.info(f"[Trainer] Froze ALL encoder layers (classifier head kept trainable).")

        elif mode == "partial":
            until = freeze_cfg.get("freeze_until_layer", 0)
            frozen = 0
            for name, param in model.named_parameters():
                layer_num = self._extract_layer_num(name)
                if layer_num is not None and layer_num < until:
                    param.requires_grad = False
                    frozen += 1
            logger.info(f"[Trainer] Froze layers 0–{until-1} ({frozen} parameter tensors frozen).")

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"[Trainer] Trainable parameters after freeze: {trainable:,}")

    def _extract_layer_num(self, param_name: str) -> Optional[int]:
        """Extract layer index from parameter name for any BERT-family model."""
        import re
        patterns = [
            r"encoder\.layer\.(\d+)\.",      # BERT, RoBERTa, ELECTRA
            r"transformer\.layer\.(\d+)\.",  # DistilBERT
        ]
        for pat in patterns:
            m = re.search(pat, param_name)
            if m:
                return int(m.group(1))
        return None

    # ── PEFT / LoRA ───────────────────────────────────────────────────

    def _apply_lora(self, model, arch: str):
        try:
            from peft import get_peft_model, LoraConfig, TaskType
        except ImportError:
            logger.warning("[Trainer] 'peft' library not installed — skipping LoRA. Run: pip install peft")
            return model

        cfg             = self.peft_cfg
        target_modules  = cfg.get("target_modules", {}).get(arch, ["query", "value"])
        task_type       = TaskType.SEQ_CLS

        lora_config = LoraConfig(
            task_type      = task_type,
            r              = cfg.get("r", 16),
            lora_alpha     = cfg.get("lora_alpha", 32),
            lora_dropout   = cfg.get("lora_dropout", 0.1),
            bias           = cfg.get("bias", "none"),
            target_modules = target_modules,
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
        logger.info(f"[Trainer] LoRA applied — r={cfg.get('r',16)}, alpha={cfg.get('lora_alpha',32)}, targets={target_modules}")
        return model

    # ── Tokenization ──────────────────────────────────────────────────

    def _tokenize(self, df, tokenizer) -> Dataset:
        text_col  = self.cfg.get("text_column",  "clean_text")
        label_col = self.cfg.get("label_column", "label")

        ds = Dataset.from_pandas(
            df[[text_col, label_col]]
            .rename(columns={label_col: "labels"})
            .reset_index(drop=True)
        )

        def tokenize_fn(batch):
            return tokenizer(
                batch[text_col],
                truncation = True,
                padding    = "max_length",
                max_length = self.cfg.get("max_length", 128),
            )

        ds = ds.map(tokenize_fn, batched=True)
        ds = ds.remove_columns([text_col])
        ds.set_format("torch")
        return ds

    # ── Training arguments ────────────────────────────────────────────

    def _build_args(self, hp: dict, save_dir: Path) -> TrainingArguments:
        cfg = self.cfg
        return TrainingArguments(
            output_dir                  = str(save_dir / "checkpoints"),
            per_device_train_batch_size = hp.get("per_device_train_batch_size", 16),
            per_device_eval_batch_size  = hp.get("per_device_eval_batch_size", 32),
            gradient_accumulation_steps = hp.get("gradient_accumulation_steps", 1),
            num_train_epochs            = hp.get("num_train_epochs", 4),
            learning_rate               = hp.get("learning_rate", 2e-5),
            warmup_ratio                = hp.get("warmup_ratio", 0.1),
            weight_decay                = hp.get("weight_decay", 0.01),
            lr_scheduler_type           = hp.get("lr_scheduler_type", "linear"),
            fp16                        = cfg.get("fp16", False),
            seed                        = cfg.get("seed", 42),
            logging_steps               = cfg.get("logging_steps", 10),
            save_strategy               = cfg.get("save_strategy", "epoch"),
            evaluation_strategy         = cfg.get("evaluation_strategy", "epoch"),
            load_best_model_at_end      = cfg.get("load_best_model_at_end", True),
            metric_for_best_model       = cfg.get("metric_for_best_model", "f1"),
            greater_is_better           = cfg.get("greater_is_better", True),
            save_total_limit            = cfg.get("save_total_limit", 2),
            dataloader_num_workers      = cfg.get("dataloader_num_workers", 0),
            report_to                   = "none",
        )

    # ── Metrics ───────────────────────────────────────────────────────

    def _make_compute_metrics(self):
        task_type  = self.task_type
        num_labels = self.num_labels

        def compute_metrics(eval_pred):
            from sklearn.metrics import f1_score, accuracy_score
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=-1)
            avg   = "binary" if task_type == "binary" else "weighted"
            return {
                "f1":       float(f1_score(labels, preds, average=avg, zero_division=0)),
                "accuracy": float(accuracy_score(labels, preds)),
            }
        return compute_metrics

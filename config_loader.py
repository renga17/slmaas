"""
config/config_loader.py
Loads and validates config.json for SLM Fine-Tuning Service v2.
"""

import json
from pathlib import Path


class ConfigLoader:
    REQUIRED_SECTIONS        = ["service", "task", "data_preparation", "data_sampling",
                                 "models", "hyperparameter_tuning", "peft_lora",
                                 "training", "evaluation", "post_training", "inference"]
    VALID_TASK_TYPES         = ["binary", "multiclass"]
    VALID_STRATEGIES         = ["random", "date", "month"]
    VALID_TUNING_MODES       = ["range", "custom", "default"]
    VALID_FREEZE_MODES       = ["all", "partial"]
    SUPPORTED_FORMATS        = ["csv", "parquet", "json", "jsonl"]
    REQUIRED_MODEL_FIELDS    = ["id", "name", "model_path", "architecture", "enabled",
                                 "freeze_layers", "hyperparameters"]

    def __init__(self, config_path: str = "config/config.json"):
        self.config_path = Path(config_path)
        self.config = {}

    def load(self) -> dict:
        self._read()
        self._validate()
        return self.config

    def _read(self):
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        with open(self.config_path, "r") as f:
            self.config = json.load(f)

    def _validate(self):
        missing = [s for s in self.REQUIRED_SECTIONS if s not in self.config]
        if missing:
            raise ValueError(f"Config missing required sections: {missing}")

        # Task
        task = self.config["task"]
        if task.get("type") not in self.VALID_TASK_TYPES:
            raise ValueError(f"task.type must be one of {self.VALID_TASK_TYPES}")
        if task.get("num_labels", 0) < 2:
            raise ValueError("task.num_labels must be >= 2")
        if task["type"] == "binary" and task["num_labels"] != 2:
            raise ValueError("Binary task must have num_labels=2")

        # Data preparation
        prep = self.config["data_preparation"]
        for f in ["raw_data_path", "file_format", "text_column", "output_column"]:
            if f not in prep:
                raise ValueError(f"data_preparation missing field: '{f}'")
        if prep["file_format"] not in self.SUPPORTED_FORMATS:
            raise ValueError(f"file_format must be one of {self.SUPPORTED_FORMATS}")

        # Data sampling
        s = self.config["data_sampling"]
        if s.get("strategy") not in self.VALID_STRATEGIES:
            raise ValueError(f"strategy must be one of {self.VALID_STRATEGIES}")
        if s["strategy"] in ["random", "date"]:
            tc, vc, oc = s.get("train_cutoff", 0), s.get("val_cutoff", 0), s.get("oot_cutoff", 0)
            if not (0.0 < tc < vc < oc):
                raise ValueError(f"Cutoffs must satisfy 0 < train_cutoff < val_cutoff < oot_cutoff. Got {tc}/{vc}/{oc}")
            if abs(oc - 1.0) > 1e-6:
                raise ValueError("oot_cutoff must be 1.0")
        if s["strategy"] == "month":
            ms = s.get("month_splits", {})
            for split in ["train", "val", "oot"]:
                if split not in ms:
                    raise ValueError(f"month_splits missing '{split}' key")

        # Models
        models = self.config["models"]
        if not isinstance(models, list) or len(models) == 0:
            raise ValueError("models must be a non-empty list")
        for i, m in enumerate(models):
            for f in self.REQUIRED_MODEL_FIELDS:
                if f not in m:
                    raise ValueError(f"Model[{i}] '{m.get('id','?')}' missing field: '{f}'")
            fl = m["freeze_layers"]
            if fl.get("enabled") and fl.get("mode") not in self.VALID_FREEZE_MODES:
                raise ValueError(f"Model '{m['id']}' freeze_layers.mode must be one of {self.VALID_FREEZE_MODES}")
        if not [m for m in models if m.get("enabled")]:
            raise ValueError("At least one model must have enabled: true")

        # Hyperparameter tuning
        ht = self.config["hyperparameter_tuning"]
        if ht.get("mode") not in self.VALID_TUNING_MODES:
            raise ValueError(f"hyperparameter_tuning.mode must be one of {self.VALID_TUNING_MODES}")

        # Evaluation average — must match task
        avg = self.config["evaluation"].get("average", "binary")
        task_type = self.config["task"]["type"]
        if task_type == "multiclass" and avg == "binary":
            raise ValueError("For multiclass tasks, evaluation.average should be 'macro' or 'weighted', not 'binary'")

        # Post training student path check (only when enabled)
        distil = self.config["post_training"].get("distillation", {})
        if distil.get("enabled") and "student_model_path" not in distil:
            raise ValueError("post_training.distillation.student_model_path required when distillation enabled")

    # ── On-demand path validation ──────────────────────────────────────

    def validate_data_path(self):
        path = Path(self.config["data_preparation"]["raw_data_path"])
        if not path.exists():
            raise FileNotFoundError(
                f"raw_data_path not found: '{path}'\n"
                f"  → Update data_preparation.raw_data_path in config.json"
            )

    def validate_model_paths(self):
        errors = []
        for m in self.config.get("models", []):
            if not m.get("enabled"):
                continue
            if not Path(m["model_path"]).exists():
                errors.append(f"  Model '{m['id']}': model_path not found → '{m['model_path']}'")
        distil = self.config.get("post_training", {}).get("distillation", {})
        if distil.get("enabled"):
            sp = distil.get("student_model_path", "")
            if sp and not Path(sp).exists():
                errors.append(f"  Distillation student_model_path not found → '{sp}'")
        if errors:
            raise FileNotFoundError(
                "Model path validation failed:\n" + "\n".join(errors) +
                "\n  → Update model_path values in config.json"
            )

    # ── Properties ──────────────────────────────────────────────────────

    @property
    def task(self) -> dict:
        return self.config.get("task", {})

    @property
    def enabled_models(self) -> list:
        return [m for m in self.config.get("models", []) if m.get("enabled")]

    @property
    def data_preparation(self) -> dict:
        return self.config.get("data_preparation", {})

    @property
    def data_sampling(self) -> dict:
        return self.config.get("data_sampling", {})

    @property
    def hyperparameter_tuning(self) -> dict:
        return self.config.get("hyperparameter_tuning", {})

    @property
    def peft_lora(self) -> dict:
        return self.config.get("peft_lora", {})

    @property
    def training(self) -> dict:
        cfg = self.config.get("training", {})
        cfg.setdefault("text_column",  self.data_preparation.get("output_column", "clean_text"))
        cfg.setdefault("label_column", self.task.get("label_column", "label"))
        cfg.setdefault("num_labels",   self.task.get("num_labels", 2))
        return cfg

    @property
    def evaluation(self) -> dict:
        return self.config.get("evaluation", {})

    @property
    def post_training(self) -> dict:
        return self.config.get("post_training", {})

    @property
    def inference(self) -> dict:
        return self.config.get("inference", {})

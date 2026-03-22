"""
inference/inference_pipeline.py

CPU-only inference pipeline for the best fine-tuned model.
Supports single text, batch list, and DataFrame inputs.
Returns label predictions with confidence scores.

Usage:
    pipeline = InferencePipeline.from_config(loader.inference, loader.data_preparation)
    result   = pipeline.predict("customer called about billing issue")
    results  = pipeline.predict_batch(["text1", "text2", ...])
    df_out   = pipeline.predict_dataframe(df, text_column="text")
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Union

import numpy as np
import torch
import pandas as pd
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)


class InferencePipeline:
    """
    CPU-only inference. Loads once, runs as many predictions as needed.

    Args:
        model_dir           : path to fine-tuned model directory
        max_length          : tokenizer max sequence length
        batch_size          : number of samples per inference batch
        return_probabilities: include class probabilities in output
        task_type           : "binary" or "multiclass"
    """

    def __init__(
        self,
        model_dir:            str,
        max_length:           int  = 128,
        batch_size:           int  = 32,
        return_probabilities: bool = True,
        task_type:            str  = "binary",
        text_preprocessor               = None,
    ):
        self.model_dir            = model_dir
        self.max_length           = max_length
        self.batch_size           = batch_size
        self.return_probabilities = return_probabilities
        self.task_type            = task_type
        self.preprocessor         = text_preprocessor
        self.device               = torch.device("cpu")

        self.tokenizer = None
        self.model     = None
        self._loaded   = False

    @classmethod
    def from_config(cls, inference_cfg: dict, prep_cfg: dict = None, task_cfg: dict = None) -> "InferencePipeline":
        from data.data_preparation import DataPreparation, _build_config, PreprocessConfig
        preprocessor = None
        if prep_cfg:
            preprocessor = DataPreparation(config=_build_config(prep_cfg))
        return cls(
            model_dir            = inference_cfg.get("model_dir", "./outputs/best_model"),
            max_length           = inference_cfg.get("max_length", 128),
            batch_size           = inference_cfg.get("batch_size", 32),
            return_probabilities = inference_cfg.get("return_probabilities", True),
            task_type            = (task_cfg or {}).get("type", "binary"),
            text_preprocessor    = preprocessor,
        )

    # ── Load ──────────────────────────────────────────────────────────

    def load(self):
        if self._loaded:
            return
        path = Path(self.model_dir)
        if not path.exists():
            raise FileNotFoundError(
                f"[Inference] model_dir not found: '{path}'\n"
                f"  → Update inference.model_dir in config.json or run the training pipeline first."
            )
        logger.info(f"[Inference] Loading model from: {path}")
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), use_fast=True, local_files_only=True)
        self.model     = AutoModelForSequenceClassification.from_pretrained(str(path), local_files_only=True)
        self.model.eval()
        self.model.to(self.device)
        self._loaded = True
        logger.info(f"[Inference] Model loaded on CPU. Labels: {self.model.config.id2label}")

    # ── Predict single text ───────────────────────────────────────────

    def predict(self, text: str) -> Dict:
        """
        Predict label for a single text string.
        Returns: {"label": "0", "label_id": 0, "confidence": 0.92, "probabilities": {...}}
        """
        self.load()
        results = self._predict_texts([text])
        return results[0]

    # ── Predict batch (list of strings) ──────────────────────────────

    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """
        Predict labels for a list of texts.
        Returns: list of result dicts, one per input text.
        """
        self.load()
        return self._predict_texts(texts)

    # ── Predict from DataFrame ────────────────────────────────────────

    def predict_dataframe(
        self,
        df:          pd.DataFrame,
        text_column: str = "text",
        output_label_col: str = "predicted_label",
        output_conf_col:  str = "confidence",
    ) -> pd.DataFrame:
        """
        Run inference on a DataFrame column.
        Returns original DataFrame with appended prediction columns.
        """
        self.load()
        if text_column not in df.columns:
            raise ValueError(f"[Inference] Column '{text_column}' not found in DataFrame.")

        texts   = df[text_column].astype(str).tolist()
        results = self._predict_texts(texts)

        df = df.copy()
        df[output_label_col] = [r["label"]      for r in results]
        df[output_conf_col]  = [r["confidence"] for r in results]

        if self.return_probabilities:
            labels = list(results[0]["probabilities"].keys())
            for lbl in labels:
                df[f"prob_{lbl}"] = [r["probabilities"].get(lbl, 0.0) for r in results]

        return df

    # ── Core inference ────────────────────────────────────────────────

    def _predict_texts(self, texts: List[str]) -> List[Dict]:
        if self.preprocessor:
            texts = [self.preprocessor._clean_text(t) for t in texts]

        all_results = []
        start       = time.time()

        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i: i + self.batch_size]
            batch_results = self._run_batch(batch_texts)
            all_results.extend(batch_results)

        elapsed = round(time.time() - start, 3)
        logger.info(f"[Inference] {len(texts)} samples in {elapsed}s ({len(texts)/elapsed:.1f} samples/sec)")

        return all_results

    def _run_batch(self, texts: List[str]) -> List[Dict]:
        inputs = self.tokenizer(
            texts,
            truncation      = True,
            padding         = "max_length",
            max_length      = self.max_length,
            return_tensors  = "pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits

        probs    = self._softmax(logits.numpy())
        pred_ids = np.argmax(probs, axis=-1)
        id2label = self.model.config.id2label

        results = []
        for j, pred_id in enumerate(pred_ids):
            label     = id2label.get(int(pred_id), str(pred_id))
            confidence = round(float(probs[j, pred_id]), 4)
            result = {
                "label":      label,
                "label_id":   int(pred_id),
                "confidence": confidence,
            }
            if self.return_probabilities:
                result["probabilities"] = {
                    id2label.get(k, str(k)): round(float(probs[j, k]), 4)
                    for k in range(probs.shape[1])
                }
            results.append(result)

        return results

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        exp = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        return exp / exp.sum(axis=-1, keepdims=True)

    # ── Throughput test ───────────────────────────────────────────────

    def benchmark(self, n_samples: int = 100, text: str = "sample call transcript text"):
        """Quick throughput benchmark on CPU."""
        self.load()
        texts   = [text] * n_samples
        start   = time.time()
        results = self._predict_texts(texts)
        elapsed = time.time() - start
        tps     = n_samples / elapsed
        print(f"\n  [Inference Benchmark]")
        print(f"  Samples     : {n_samples}")
        print(f"  Total time  : {elapsed:.2f}s")
        print(f"  Throughput  : {tps:.1f} samples/sec")
        print(f"  Latency/sample: {elapsed/n_samples*1000:.1f}ms\n")
        return {"throughput_per_sec": round(tps, 2), "latency_ms": round(elapsed/n_samples*1000, 2)}

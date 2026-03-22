# SLM Fine-Tuning Service v2.0

A config-driven, end-to-end pipeline for fine-tuning BERT-family language models on call transcript classification. Supports binary and multiclass tasks, seven model architectures, three hyperparameter tuning modes, layer freezing, PEFT/LoRA, and CPU-only inference — all controlled from a single `config.json`.

---

## Project Structure

```
slm-service/
├── config/
│   ├── config.json              ← Single source of truth — edit this only
│   └── config_loader.py         ← Validates all config sections
├── data/
│   ├── data_preparation.py      ← 10-step cleaning pipeline, loads from raw_data_path
│   └── data_sampling.py         ← Train/Val/OOT splits: random, date, or month
├── training/
│   └── model_trainer.py         ← 7 models, HP tuning modes, layer freeze, LoRA
├── evaluation/
│   └── model_evaluator.py       ← Binary + multiclass metrics, best model selection
├── post_training/
│   └── post_trainer.py          ← Knowledge distillation + dynamic quantization
├── inference/
│   └── inference_pipeline.py    ← CPU-only inference: single, batch, DataFrame
├── docs/
│   ├── User_Guidance.docx       ← How to set up and run the service
│   ├── Service_Explanation.docx ← Architecture and module details
│   └── Accelerator_Presentation.docx ← Positioning deck for stakeholders
├── main.py                      ← Entry point — run all or select steps
└── requirements.txt
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download NLTK stopwords (once)
python -c "import nltk; nltk.download('stopwords')"

# 3. Set paths in config/config.json
#    - data_preparation.raw_data_path
#    - data_preparation.osds_nltk_data_root
#    - models[*].model_path

# 4. Run
python main.py
```

---

## Run Commands

```bash
python main.py                                          # all steps
python main.py --steps prep sample                     # data pipeline only
python main.py --steps train eval                      # ML pipeline only
python main.py --steps prep sample train eval post     # full without inference
python main.py --steps infer                           # inference only
python main.py --config /path/to/config.json           # custom config path
```

---

## Configuration Guide

### Task

```json
"task": {
  "type": "binary",        // "binary" or "multiclass"
  "num_labels": 2,
  "label_column": "label"
}
```

### Data Preparation

| Field | Description |
|---|---|
| `raw_data_path` | Absolute path to your CSV/parquet/json file |
| `file_format` | `csv`, `parquet`, `json`, or `jsonl` |
| `generate_month_column` | `true` — creates `call_month` from date column |
| `osds_nltk_data_root` | Path to NLTK data folder on your server |
| `remove_common_phrases.phrases` | List of scripted phrases to strip |
| `remove_custom_stopwords.words` | Filler words: `["um", "uh", "hmm"]` |
| `remove_ngrams.unwanted_trigrams` | List of 3-word sequences to remove |
| `remove_ngrams.unwanted_bigrams` | List of 2-word sequences to remove |

### Data Sampling

| Strategy | Description |
|---|---|
| `random` | Stratified by class. Cutoffs: `train_cutoff=0.70`, `val_cutoff=0.85`, `oot_cutoff=1.0` |
| `date` | Chronological. Oldest → train, newest → OOT. Prevents data leakage. |
| `month` | Assign months to splits via `month_splits.train/val/oot` lists |

### Models

Enable/disable each model with `"enabled": true/false`:

| Model ID | Architecture | Parameters |
|---|---|---|
| `tinybert` | BERT | ~14M |
| `bert_base` | BERT | ~110M |
| `distilbert` | DistilBERT | ~66M |
| `roberta_base` | RoBERTa | ~125M |
| `roberta_large` | RoBERTa | ~355M |
| `electra_base` | ELECTRA | ~110M |
| `electra_large` | ELECTRA | ~335M |

### Hyperparameter Tuning

```json
"hyperparameter_tuning": {
  "enabled": true,
  "mode": "default"    // "default" | "custom" | "range"
}
```

| Mode | Behaviour |
|---|---|
| `default` | Uses per-model `hyperparameters` block |
| `custom` | All models use values from `hyperparameter_tuning.custom` |
| `range` | Grid search over all combinations in `hyperparameter_tuning.range` |

### Layer Freezing (per model)

```json
"freeze_layers": {
  "enabled": false,
  "mode": "partial",         // "all" or "partial"
  "freeze_until_layer": 6    // freeze layers 0 to N-1
}
```

### PEFT / LoRA

```json
"peft_lora": {
  "enabled": false,
  "r": 16,
  "lora_alpha": 32,
  "lora_dropout": 0.1
}
```

---

## Inference

```python
from inference.inference_pipeline import InferencePipeline
from config.config_loader import ConfigLoader

loader   = ConfigLoader("config/config.json")
loader.load()
pipeline = InferencePipeline.from_config(loader.inference, loader.data_preparation, loader.task)

# Single prediction
result = pipeline.predict("customer called about billing issue")
# {"label": "1", "label_id": 1, "confidence": 0.94, "probabilities": {"0": 0.06, "1": 0.94}}

# Batch
results = pipeline.predict_batch(["text1", "text2"])

# DataFrame
df_out = pipeline.predict_dataframe(df, text_column="text")
# Adds columns: predicted_label, confidence, prob_0, prob_1

# Benchmark
pipeline.benchmark(n_samples=100)
```

---

## Outputs

```
outputs/
├── tinybert/best_model/        ← fine-tuned weights + tokenizer
├── bert_base/best_model/
├── distilbert/best_model/
├── best_model/                 ← copy of winning model (used by inference)
├── distilled_model/best_model/ ← if distillation enabled
└── quantized_model/            ← if quantization enabled
logs/
└── run_YYYYMMDD_HHMMSS.log     ← timestamped log per run
```

---

## Common Issues

| Error | Fix |
|---|---|
| `raw_data_path not found` | Set full absolute path in `data_preparation.raw_data_path` |
| `model_path not found` | Set full absolute paths under `models[*].model_path` |
| `evaluation_strategy` error | Already fixed in v2 — ensure you are using this version |
| `TypeError: keys must be str/int` | Fixed in v2 — `label_map` values cast to native Python `int` |
| `NLTK stopwords not found` | Run `python -c "import nltk; nltk.download('stopwords')"` |
| `CUDA out of memory` | Reduce `per_device_train_batch_size` or increase `gradient_accumulation_steps` |
| `peft` import error | Run `pip install peft>=0.9.0` |

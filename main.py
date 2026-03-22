"""
main.py — SLM Fine-Tuning Service v2 Entry Point

Run:
    python main.py                              # all steps
    python main.py --steps prep sample         # data only
    python main.py --steps train eval          # ML pipeline
    python main.py --steps infer               # inference only
"""

import argparse
import logging
import os
from datetime import datetime
from pathlib import Path

from config.config_loader import ConfigLoader
from data.data_preparation import DataPreparation
from data.data_sampling import DataSampling

os.makedirs("./logs", exist_ok=True)
log_file = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "logs",
    f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
)
os.makedirs(os.path.dirname(log_file), exist_ok=True)

logging.basicConfig(
    level    = logging.INFO,
    format   = "%(levelname)s | %(message)s",
    handlers = [
        logging.StreamHandler(),
        logging.FileHandler(log_file, encoding="utf-8"),
    ]
)
logger = logging.getLogger(__name__)

ALL_STEPS = ["prep", "sample", "train", "eval", "post", "infer"]


def main(config_path: str, steps: list):
    print("=" * 60)
    print("  SLM Fine-Tuning Service  v2.0")
    print("=" * 60)

    loader = ConfigLoader(config_path)
    config = loader.load()
    service = config["service"]

    print(f"\n  Service   : {service['name']}  v{service['version']}")
    print(f"  Task      : {loader.task['type']} ({loader.task['num_labels']} labels)")
    print(f"  Steps     : {steps}")
    print(f"  Log file  : {log_file}")
    print(f"\n  Enabled models:")
    for m in loader.enabled_models:
        lora = " [LoRA]" if loader.peft_lora.get("enabled") else ""
        freeze = f" [freeze={m['freeze_layers']['mode']}]" if m["freeze_layers"].get("enabled") else ""
        print(f"    - [{m['id']}] {m['name']}{lora}{freeze}")
    print(f"\n  HP tuning mode : {loader.hyperparameter_tuning.get('mode','default')}")
    print(f"  Raw data       : {loader.data_preparation['raw_data_path']}")
    print("\n  Config loaded and validated successfully.\n")

    clean_df          = None
    splits            = {}
    all_train_results = []
    all_eval_results  = []
    best_result       = None

    # ── Step 1: Data Preparation ──────────────────────────────────────
    if "prep" in steps:
        print(f"\n{'='*60}")
        print("  Step 1 — Data Preparation")
        print(f"{'='*60}")
        loader.validate_data_path()
        prep     = DataPreparation.from_config(loader.data_preparation)
        clean_df = prep.run()
        prep.summary(clean_df)

    # ── Step 2: Data Sampling ─────────────────────────────────────────
    if "sample" in steps:
        print(f"\n{'='*60}")
        print("  Step 2 — Data Sampling")
        print(f"{'='*60}")
        if clean_df is None:
            raise RuntimeError("'sample' requires 'prep' to run first.")
        sampler = DataSampling.from_config(loader.data_sampling, loader.task)
        splits  = sampler.run(clean_df)

    # ── Step 3: Training ──────────────────────────────────────────────
    if "train" in steps:
        print(f"\n{'='*60}")
        print("  Step 3 — Model Training & Fine-Tuning")
        print(f"{'='*60}")
        if not splits:
            raise RuntimeError("'train' requires 'prep' and 'sample' to run first.")
        loader.validate_model_paths()
        from training.model_trainer import ModelTrainer

        trainer = ModelTrainer(
            training_cfg = loader.training,
            ht_cfg       = loader.hyperparameter_tuning,
            peft_cfg     = loader.peft_lora,
            task_cfg     = loader.task,
            output_dir   = service["output_dir"],
        )
        all_train_results = trainer.run_all(loader.enabled_models, splits)
        print(f"\n  Training complete — {len(all_train_results)} run(s) finished.")

    # ── Step 4: Evaluation ────────────────────────────────────────────
    if "eval" in steps:
        print(f"\n{'='*60}")
        print("  Step 4 — Model Evaluation")
        print(f"{'='*60}")
        if not all_train_results:
            raise RuntimeError("'eval' requires 'train' to run first.")
        from evaluation.model_evaluator import ModelEvaluator

        evaluator = ModelEvaluator(loader.evaluation, loader.training, loader.task)
        for tr in all_train_results:
            er = evaluator.run(tr, splits)
            all_eval_results.append(er)

        best_result = ModelEvaluator.select_best(
            all_eval_results,
            primary_metric = loader.evaluation.get("primary_metric", "f1"),
            split          = "val",
        )
        # Save best model path for inference
        best_path = Path(service["output_dir"]) / "best_model"
        import shutil
        if Path(best_result["model_dir"]).exists():
            if best_path.exists():
                shutil.rmtree(best_path)
            shutil.copytree(best_result["model_dir"], best_path)
        print(f"  ✓ Best model : {best_result['model_name']}")
        print(f"  ✓ Saved at   : {best_path}")

    # ── Step 5: Post Training ─────────────────────────────────────────
    if "post" in steps:
        print(f"\n{'='*60}")
        print("  Step 5 — Post Training")
        print(f"{'='*60}")
        if not best_result and not all_train_results:
            raise RuntimeError("'post' requires 'train' and 'eval' to run first.")
        loader.validate_model_paths()
        from post_training.post_trainer import PostTrainer

        post   = PostTrainer(loader.post_training, loader.training, loader.task, service["output_dir"])
        source = best_result or {"model_dir": all_train_results[0].model_dir, "model_name": all_train_results[0].model_name}

        distil_result = post.run_distillation(source, splits["train"], splits["val"])
        quant_source  = distil_result.get("student_model_dir", source["model_dir"]) if distil_result.get("enabled") else source["model_dir"]
        post.run_quantization(quant_source)

    # ── Step 6: Inference ─────────────────────────────────────────────
    if "infer" in steps:
        print(f"\n{'='*60}")
        print("  Step 6 — Inference Pipeline")
        print(f"{'='*60}")
        from inference.inference_pipeline import InferencePipeline

        pipeline = InferencePipeline.from_config(
            inference_cfg = loader.inference,
            prep_cfg      = loader.data_preparation,
            task_cfg      = loader.task,
        )
        pipeline.load()
        pipeline.benchmark(n_samples=50)
        print("  Inference pipeline ready. Use pipeline.predict(text) for single prediction.")
        print("  Use pipeline.predict_dataframe(df) for batch inference on a DataFrame.")

    print(f"\n{'='*60}")
    print("  Pipeline complete.")
    print(f"  Log saved to: {log_file}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SLM Fine-Tuning Service v2")
    parser.add_argument("--config", default="config/config.json")
    parser.add_argument(
        "--steps", nargs="+", default=ALL_STEPS, choices=ALL_STEPS,
        help="Steps to run. E.g: --steps prep sample train eval"
    )
    args = parser.parse_args()
    main(args.config, args.steps)

import argparse
import subprocess
import sys
from pathlib import Path


def run_step(cmd: list[str]):
    print(f"\n>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description="One-command ABSA baseline pipeline runner.")
    parser.add_argument("--skip-data", action="store_true", help="Skip dataset download/preprocessing.")
    parser.add_argument("--skip-train", action="store_true", help="Skip baseline training.")
    parser.add_argument("--skip-viz", action="store_true", help="Skip visualization generation.")
    parser.add_argument("--run-llm", action="store_true", help="Run optional multilingual transformer fine-tuning.")
    parser.add_argument("--max-rows-per-split", type=int, default=None, help="Debug cap for data processing.")
    parser.add_argument("--max-features", type=int, default=20000)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--llm-model-name", default="xlm-roberta-base")
    parser.add_argument("--llm-epochs", type=float, default=1.0)
    parser.add_argument("--llm-train-batch-size", type=int, default=8)
    parser.add_argument("--llm-eval-batch-size", type=int, default=8)
    parser.add_argument("--llm-learning-rate", type=float, default=2e-5)
    parser.add_argument("--llm-max-train-samples", type=int, default=120000)
    parser.add_argument("--llm-max-validation-samples", type=int, default=30000)
    args = parser.parse_args()

    python = sys.executable
    root = Path(__file__).resolve().parent

    if not args.skip_data:
        cmd = [python, str(root / "data_manager.py")]
        if args.max_rows_per_split is not None:
            cmd += ["--max-rows-per-split", str(args.max_rows_per_split)]
        run_step(cmd)

    if not args.skip_train:
        run_step(
            [
                python,
                str(root / "train_baseline.py"),
                "--max-features",
                str(args.max_features),
                "--max-iter",
                str(args.max_iter),
            ]
        )

    if not args.skip_viz:
        run_step([python, str(root / "visualize_data.py")])

    if args.run_llm:
        run_step(
            [
                python,
                str(root / "train_llm.py"),
                "--model-name",
                args.llm_model_name,
                "--epochs",
                str(args.llm_epochs),
                "--train-batch-size",
                str(args.llm_train_batch_size),
                "--eval-batch-size",
                str(args.llm_eval_batch_size),
                "--learning-rate",
                str(args.llm_learning_rate),
                "--max-train-samples",
                str(args.llm_max_train_samples),
                "--max-validation-samples",
                str(args.llm_max_validation_samples),
            ]
        )

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()

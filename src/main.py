"""Model development pipeline.

    python -m src.main --quick        # minutes: check that everything runs
    python -m src.main                # full: data ... release
    python -m src.main --no-tune      # skip tuning and the tuned production run
    python -m src.main evaluate release   # chosen stages only

Interrupted? Run the same command again: finished training is skipped or resumed.
"""
import argparse
import os
import sys
import time
import traceback

STAGES = ["data", "analyze", "train", "tune", "final", "evaluate", "release"]


def run_stage(name, tuned):
    # imported here so --quick is already set when configuration is read
    if name == "data":
        from src.data.dataset import prepare as stage
    elif name == "analyze":
        from src.data.features import analyze as stage
    elif name == "train":
        from src.training.trainer import train_baselines as stage
    elif name == "tune":
        from src.optimization.tuning import tune as stage
    elif name == "final":
        from src.optimization.tuning import train_final as stage
    elif name == "evaluate":
        from src.evaluation.metrics import evaluate_all
        return evaluate_all(tuned)
    else:
        from src.release.publish import release as stage
    stage()


def main():
    parser = argparse.ArgumentParser(description="VisionOps model development")
    parser.add_argument("stages", nargs="*", help=f"any of: {', '.join(STAGES)}")
    parser.add_argument("--quick", action="store_true", help="tiny test run")
    parser.add_argument("--no-tune", action="store_true", help="skip tune and final")
    args = parser.parse_args()
    unknown = set(args.stages) - set(STAGES)
    if unknown:
        parser.error(f"unknown stage: {', '.join(sorted(unknown))}")
    if args.quick:
        os.environ["VISIONOPS_QUICK"] = "1"  # inherited by training processes
    names = args.stages or [s for s in STAGES
                            if not (args.no_tune and s in ("tune", "final"))]

    missing = []  # fail now, not after hours of training
    for package in ("torch", "ultralytics", "pandas", "optuna", "onnx", "onnxruntime"):
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    if missing:
        sys.exit(f"Missing {missing}. Run: python -m pip install -r src/requirements.txt")

    from src.utils.config import WORK
    for name in names:
        print(f"\n===== {name} =====", flush=True)
        start = time.time()
        try:
            run_stage(name, not args.no_tune)
        except Exception:
            WORK.mkdir(parents=True, exist_ok=True)
            (WORK / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
            traceback.print_exc()
            sys.exit(f"Stage '{name}' failed. Details: {WORK / 'error.log'}")
        print(f"===== {name} done in {(time.time() - start) / 60:.1f} min =====", flush=True)


if __name__ == "__main__":
    main()

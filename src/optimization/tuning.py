"""Optuna search on the best baseline, then train the production candidate with full epochs."""
import json

import optuna

from src.training.trainer import baseline_names, best_score, build_config, train_run
from src.utils import state
from src.utils.config import WORK, load_config

BEST = WORK / "best_params.json"
CANDIDATE = "tuned_production"


def _best_baseline():
    names = baseline_names()
    name = max(names, key=best_score)
    model, experiment = names[name]
    return name, model, load_config("train")["experiments"][experiment]


def tune():
    settings = load_config("tuning")
    name, model, recipe = _best_baseline()
    key = state.fingerprint(name, recipe, settings["epochs"], settings["space"],
                            load_config("train")["common"]["imgsz"], state.read("data")["fp"])

    def objective(trial):
        params = {k: trial.suggest_float(k, **spec) for k, spec in settings["space"].items()}
        cfg = build_config(recipe, {**params, "epochs": settings["epochs"]})
        run = f"trial_{trial.number}"
        train_run(run, model, cfg, "trials")
        return best_score(run, "trials")

    study = optuna.create_study(
        direction="maximize", study_name=key, load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
        storage=f"sqlite:///{(WORK / 'optuna.db').as_posix()}")

    def completed():
        return [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]

    remaining = max(settings["trials"] - len(completed()), 0)
    print(f"Tuning {name}: {remaining} trials to run")
    study.optimize(objective, n_trials=remaining, catch=(RuntimeError,))
    if not completed():
        raise RuntimeError("Every trial failed. See the errors above.")
    study.trials_dataframe().to_csv(WORK / "tuning_trials.csv", index=False)
    BEST.write_text(json.dumps({"baseline": name, "params": study.best_params}, indent=2),
                    encoding="utf-8")


def train_final():
    if not BEST.is_file():
        raise FileNotFoundError("Run the tune stage first: python -m src.main tune")
    best = json.loads(BEST.read_text(encoding="utf-8"))
    model, experiment = baseline_names()[best["baseline"]]
    recipe = load_config("train")["experiments"][experiment]
    train_run(CANDIDATE, model, build_config(recipe, best["params"]))

# src: model development

    python -m src.main                      # all stages
    python -m src.main --quick              # test run, output in artifacts/quick
    python -m src.main --no-tune            # train -> evaluate -> release
    python -m src.main evaluate release     # only these stages

| Stage | What happens |
|---|---|
| `data` | download, check labels, write train/val/test lists |
| `analyze` | image and box statistics (parallel) |
| `train` | every model x recipe in `train.yaml` |
| `tune` | Optuna search on the best baseline |
| `final` | train the **production candidate** with the best parameters and full epochs |
| `evaluate` | every model on train, val and test; deltas against the champion |
| `release` | gate, per-class metrics, INT8 report, write the bundle |

**Champion** = best validation mAP50-95. The tuned model is not assumed to win.
**Gate** = test mAP50-95 above the minimum and not clearly worse than the released model.

## Interruptions and errors
Run the same command again. Finished runs are skipped, interrupted ones resume.
Each training runs in its own process. GPU out of memory halves the batch; a data loader
crash sets workers to 0. The last error is in `artifacts/dev/error.log` (`quick` for test runs).
If settings or data change, affected runs train again. To start over, delete `artifacts/dev`.

## Image loading
Images are read by `workers` parallel processes. `cache: disk` in `data.yaml` saves decoded
copies so later epochs are faster; it needs several GB (set `false` to disable). Ultralytics
skips the cache if the disk is too full. Latency benchmarking deliberately uses one image at a time.

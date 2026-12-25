# configs

| File | Controls |
|---|---|
| `construction-ppe.yaml` | dataset URL and class names |
| `data.yaml` | download folder, test split size, image caching |
| `train.yaml` | models, baseline recipes, epochs, batch, device |
| `tuning.yaml` | Optuna trials and search space |
| `evaluation.yaml` | champion metric, release gate, compression |
| `quick.yaml` | overrides used by `--quick` |

The app is configured separately with environment variables (see `app/README.md`).

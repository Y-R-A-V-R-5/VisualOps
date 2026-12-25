# VisualOps

**Production-oriented PPE detection for construction environments**

VisualOps is an end-to-end computer vision system that:

1. trains and compares YOLO baselines,
2. tunes a production candidate,
3. evaluates candidates on held-out data,
4. applies a release gate, and
5. serves the approved model through a FastAPI web application and JSON API.

The repository separates model development (`src/`) from deployment (`app/`) and connects them only through a versioned release bundle in `artifacts/release/`.

---

## Executive Summary

The released YOLO26s baseline detects 12 construction PPE and safety classes, including helmets, gloves, vests, goggles, boots, persons, forklifts, and the corresponding missing-PPE classes.

The current model card records:

| Metric | Value |
|---|---:|
| Released model | YOLO26s SGD baseline |
| Parameters | 9.47M |
| Test mAP50-95 | 0.6086 |
| Test mAP50 | 0.8147 |
| Test F1 | 0.8178 |
| Test precision | 0.8888 |
| Test recall | 0.7574 |
| Validation mAP50-95 | 0.5827 |
| On-machine latency | 26.42 ms (~37.9 FPS) |

The release gate passed. It requires test mAP50-95 >= 0.30 and no clear regression beyond the configured 0.01 threshold against the previously released model.

> Benchmark figures are environment-specific and must not be treated as portable service-level objectives. Re-run evaluation on representative production hardware before setting latency or throughput targets.

---

## What This Repository Provides

- **Experiment management:** train multiple model and optimizer combinations with resumable, reproducible runs.
- **Hyperparameter optimization:** search the production candidate with Optuna.
- **Held-out evaluation:** compare train, validation, and test metrics; never select the champion from test data.
- **Release governance:** apply configurable quality gates and produce a machine-readable model card.
- **Model compression:** report ONNX FP32 and INT8 size, accuracy, and latency.
- **Deployment:** serve a browser dashboard and authenticated JSON API using FastAPI.
- **Prediction history:** store request metadata and annotated images in SQLite.
- **Traceability:** record model version, class list, architecture, data split, metrics, configuration, and file hash.

---

## System Architecture

```text
configs/*.yaml
      |
      v
src/main.py
  |-- data preparation
  |-- dataset analysis
  |-- baseline training
  |-- Optuna tuning
  |-- production candidate training
  |-- evaluation and benchmarking
  `-- release gate and artifact publication
             |
             v
  artifacts/release/
    |-- model.pt
    |-- model_card.json
    `-- plots/*
             |
             v
       app/main.py
             |
      +------+------+
      |             |
 FastAPI API   Jinja dashboard
      |
      v
SQLite + annotated prediction images
```

The development and application packages do not import each other. `app/` consumes only the published release contract.

---

## Repository Layout

```text
configs/                 Training, tuning, evaluation, and dataset configuration
src/
  data/                  Dataset download and feature analysis
  training/              Baseline experiment runners
  optimization/          Optuna tuning and production candidate training
  evaluation/            Metrics, benchmarking, and champion selection
  release/               Release bundle and model card generation
  utils/                 Configuration and resumable state helpers
app/
  main.py                FastAPI application
  config.py              Deployment configuration
  database/              SQLite schema and history queries
  services/              Model loading, report generation, descriptions
  templates/             Dashboard pages
  static/                CSS and browser JavaScript
artifacts/
  dev/                   Development runs and evaluation evidence
  app/                  Runtime database and prediction images
  release/               Released model card and plots
tests/                   Application and architectural regression tests
```

---

## Supported Workflow

### 1. Set Up the Environment

Python 3.12+ is expected.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Install a PyTorch CUDA build appropriate for your machine first.
python -m pip install -r requirements.txt
python -m pip install -r src/requirements.txt
```

The root requirements file also documents a known Windows workstation setup. Use a new virtual environment and verify the final CUDA/PyTorch/Ultralytics combination before a full run.

### 2. Run a Quick Development Check

```bash
python -m src.main --quick
```

This is a code-path smoke test, not a usable model. It uses one light baseline, one epoch, a small image fraction, and an intentionally low release threshold.

### 3. Run the Full Pipeline

```bash
python -m src.main
```

Stages execute in order:

| Stage | Responsibility |
|---|---|
| `data` | Download and validate the construction-PPE dataset |
| `analyze` | Generate split, label, image, box, and small-object statistics |
| `train` | Train configured YOLO model and recipe combinations |
| `tune` | Optimize hyperparameters on the champion baseline |
| `final` | Train the tuned production candidate |
| `evaluate` | Evaluate all candidates and benchmark inference |
| `release` | Apply the gate and publish the deployable release bundle |

Run selected stages explicitly:

```bash
python -m src.main evaluate release
python -m src.main --no-tune
```

### 4. Start the Application

The application requires `artifacts/release/model.pt` and `artifacts/release/model_card.json`.

```bash
python -m pip install -r app/requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000`.

---

## Configuration

### Model Development

| File | Controls |
|---|---|
| `configs/construction-ppe.yaml` | Dataset source and 12 class names |
| `configs/data.yaml` | Download location, cache strategy, and test split size |
| `configs/train.yaml` | Base models, augmentations, epochs, optimizers, batch, and workers |
| `configs/tuning.yaml` | Optuna trials, epochs, and search space |
| `configs/evaluation.yaml` | Champion metric, release gate, confidence, and compression |
| `configs/quick.yaml` | Overrides for the quick smoke run |

The pipeline is resumable. Completed training runs are reused, interrupted runs resume when supported, GPU out-of-memory halves the batch, and data-loader failures reduce workers to zero.

### Deployment

| Environment variable | Default | Purpose |
|---|---|---|
| `VISIONOPS_RELEASE_DIR` | `artifacts/release` | Release bundle location |
| `VISIONOPS_DATA_DIR` | `artifacts/app` | SQLite database and prediction images |
| `DATABASE_URL` | SQLite inside `VISIONOPS_DATA_DIR` | SQLAlchemy database URL |
| `VISIONOPS_API_KEY` | unset | API and browser authentication |
| `VISIONOPS_MAX_UPLOAD_MB` | `10` | Maximum image upload size |

Example:

```bash
VISIONOPS_API_KEY='replace-with-a-secret' \
VISIONOPS_MAX_UPLOAD_MB=10 \
VISIONOPS_DATA_DIR=/var/lib/visualops \
VISIONOPS_RELEASE_DIR=/srv/visualops/release \
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

---

## Dashboard and API

| Route | Purpose |
|---|---|
| `/` | Upload an image and run detection |
| `/architecture` | Model layers, parameters, training configuration, and dataset |
| `/performance` | Metrics, candidate comparison, compression, and plots |
| `/history` | Paginated prediction history and model versions |
| `/history/{prediction_id}` | Individual prediction result |
| `/health` | Liveness response |
| `/api/v1/predict` | Detection inference |
| `/api/v1/model` | Version, hash, base model, classes, and metrics |
| `/api/v1/stats` | Application and prediction statistics |
| `/docs` | Interactive OpenAPI documentation |

Submit an image:

```bash
curl -X POST \
  -H "X-API-Key: replace-with-a-secret" \
  -F "file=@construction-site.jpg" \
  "http://127.0.0.1:8000/api/v1/predict?conf=0.25"
```

If `VISIONOPS_API_KEY` is set, all routes except `/health` require either the `X-API-Key` header or HTTP Basic authentication.

---

## Release and Model Governance

### Champion Selection

- Champion selection uses validation mAP50-95.
- Test data is withheld from champion selection and used for final release evaluation.
- Tuning does not assume a tuned candidate is better than the baseline.
- The release gate compares test mAP50-95 against both a minimum quality threshold and the current release.

### Current Release Evidence

The current model card reports:

- 700 training images and 10,415 annotated boxes
- 200 validation images
- 100 test images
- 12 classes
- A YOLO26s SGD baseline as champion
- Val/test mAP50-95 of 0.5827 / 0.6086
- A passed release gate

The tracked release card and plots document the evidence. `model.pt` is generated and must be published through the pipeline or otherwise provided with a matching SHA-256 hash.

### Deployment Contract

A valid release directory contains:

```text
artifacts/release/
  model.pt
  model_card.json
  plots/
```

The application verifies the weight file hash against `model_card.json.sha256` at startup. Restart the application after a successful release.

---

## Testing

```bash
python -m pip install pytest
pytest -q
```

The suite covers:

- FastAPI health, prediction, error, and API-key behavior
- Report rendering with missing or complete model-card fields
- Package separation between `app/` and `src/`

Tests use a temporary data directory and fake model service where appropriate, so they do not require a GPU or shipped weight file.

---

## Operations and Resilience

- The model is loaded once and inference requests are serialized to avoid concurrent model access.
- Upload bytes are bounded and the upload filename is not used as a filesystem path.
- Predictions and annotated images are stored under `VISIONOPS_DATA_DIR`.
- Database state and uploaded images need an explicit backup and retention policy.
- The application does not publish an internal model version through `/health`; use `/api/v1/model`.
- `src.main` writes stage failures to `artifacts/dev/error.log` or `artifacts/quick/error.log`.

For a public deployment:

- set `VISIONOPS_API_KEY`,
- run behind HTTPS,
- enforce reverse-proxy request limits,
- protect the database and prediction image volume,
- retain only approved images and detections,
- add monitoring for latency, throughput, error rate, drift, and per-class performance,
- benchmark the final container on the target accelerator.

---

## Known Constraints

- No Docker, CI workflow, or license file is currently included in the repository.
- The default dataset and model pipeline require external downloads and substantial disk/GPU resources.
- Disk caching may require several gigabytes of additional storage.
- The stored benchmark metrics and model-card evidence are generated by a specific workstation/run and are not guaranteed to reproduce on another stack.
- Ultralytics is AGPL-3.0 licensed; evaluate the license implications before commercial or closed-source deployment.
- Safety-critical decisions must not rely on model output alone. Human confirmation and physical controls remain necessary.

---

## Engineering Principles

- Reproducible configuration over hidden notebook state
- Resumable stages over single-run monoliths
- Validation metrics for champion selection; test metrics for final gatekeeping
- Explicit release contracts over implicit model discovery
- Hash-verified model artifacts over untracked weight files
- Separation of training and serving responsibilities
- Graceful operational failure and retained evidence

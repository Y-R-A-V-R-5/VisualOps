# app: model deployment

    python -m pip install -r app/requirements.txt
    uvicorn app.main:app                    # http://127.0.0.1:8000

Needs a release bundle. To deploy elsewhere, copy `app/` and `artifacts/release/`.

| Page | Shows |
|---|---|
| `/` | upload an image and detect |
| `/architecture` | layers, classes, training configuration, data |
| `/performance` | metrics explained, per class, model comparison, compression, plots |
| `/history` | stored predictions and released model versions |
| `/docs` | API: `/api/v1/predict`, `/api/v1/model`, `/api/v1/stats` |

| Environment variable | Default |
|---|---|
| `VISIONOPS_RELEASE_DIR` | `artifacts/release` |
| `VISIONOPS_DATA_DIR` | `artifacts/app` (database and annotated images) |
| `DATABASE_URL` | SQLite in the data folder |
| `VISIONOPS_API_KEY` | not set (open) |
| `VISIONOPS_MAX_UPLOAD_MB` | 10 |

After a new release, restart the app. It verifies the model hash and records the version.

The default binds to your machine only. Before exposing it: set the API key, put it behind HTTPS
with a request size limit, and add a retention rule for stored images. Ultralytics is AGPL-3.0;
check that licence before commercial use.

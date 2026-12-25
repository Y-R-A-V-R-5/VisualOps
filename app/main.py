"""VisionOps deployment: web pages and JSON API.    uvicorn app.main:app"""
import base64
import hmac
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app import config
from app.database import db
from app.services import descriptions, report
from app.services.model import UPLOADS, ModelService

HERE = Path(__file__).parent
templates = Jinja2Templates(directory=HERE / "templates")
# changes whenever a static file changes, so browsers never keep an old stylesheet
templates.env.globals["asset_version"] = max(f.stat().st_mtime_ns for f in (HERE / "static").iterdir())


@asynccontextmanager
async def lifespan(app):
    db.init_db()
    app.state.service = ModelService()
    yield


app = FastAPI(title="VisionOps", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


def authorised(request):
    """X-API-Key header (programs) or the key as the password in the browser prompt."""
    given = request.headers.get("x-api-key", "")
    scheme, _, value = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() == "basic":
        try:
            given = base64.b64decode(value).decode().partition(":")[2]
        except ValueError:
            return False
    return hmac.compare_digest(given.encode(), config.API_KEY.encode())


@app.middleware("http")
async def require_key(request: Request, call_next):
    if config.API_KEY and request.url.path != "/health" and not authorised(request):
        return Response("Unauthorised", 401, {"WWW-Authenticate": "Basic"})
    # Stop other websites from posting uploads through a logged-in browser
    if request.method == "POST" and request.headers.get("sec-fetch-site") == "cross-site":
        return Response("Cross-site request refused", 403)
    return await call_next(request)


def page(request, name, status=200, **context):
    card = request.app.state.service.card
    return templates.TemplateResponse(request, name, {"card": card, **context}, status_code=status)


def run_prediction(request, file, conf):
    data = file.file.read(config.MAX_UPLOAD_BYTES + 1)
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large")
    return request.app.state.service.predict(data, file.filename, conf)


@app.get("/")
def home(request: Request):
    return page(request, "detect.html", stats=db.stats())


@app.post("/detect")
def detect(request: Request, file: UploadFile = File(...), conf: float = Form(..., ge=0.01, le=1)):
    try:
        result = run_prediction(request, file, conf)
    except (ValueError, HTTPException) as error:
        message = getattr(error, "detail", str(error))
        return page(request, "detect.html", 400, stats=db.stats(), error=message)
    return RedirectResponse(f"/history/{result['id']}", 303)


@app.get("/architecture")
def architecture(request: Request):
    card = request.app.state.service.card
    return page(request, "architecture.html", components=report.components(card),
                blocks=report.blocks(card), parameters=report.parameters(card))


@app.get("/performance")
def performance(request: Request):
    card = request.app.state.service.card
    return page(request, "performance.html", metrics=descriptions.METRICS,
                columns=descriptions.COMPARE, comparison=report.comparison(card),
                per_class=report.per_class(card), compression=report.compression(card),
                plots=report.plots(config.RELEASE_DIR / "plots"), curves=report.curves(card))


@app.get("/plots/{name}")
def plot(name: str):
    path = config.RELEASE_DIR / "plots" / Path(name).name
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)


@app.get("/history")
def history(request: Request, page_no: int = Query(1, alias="page", ge=1, le=1_000_000)):
    rows, total = db.history(page_no)
    pages = max((total - 1) // config.PAGE_SIZE + 1, 1)
    return page(request, "history.html", rows=rows, page_no=page_no, pages=pages, total=total,
                models=db.models(), versions={m.id: m.version for m in db.models()})


def find(prediction_id):
    row = db.get_prediction(prediction_id)
    if not row:
        raise HTTPException(404, "No such prediction")
    return row


@app.get("/history/{prediction_id}")
def prediction(request: Request, prediction_id: int):
    return page(request, "prediction.html", row=find(prediction_id))


@app.get("/history/{prediction_id}/image")
def prediction_image(prediction_id: int):
    path = UPLOADS / find(prediction_id).image_file
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/v1/predict")
def api_predict(request: Request, file: UploadFile = File(...),
                conf: float | None = Query(None, ge=0.01, le=1)):
    try:
        return run_prediction(request, file, conf)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


@app.get("/api/v1/model")
def api_model(request: Request):
    card = request.app.state.service.card
    return {k: card[k] for k in ("version", "sha256", "run", "base_model", "classes", "metrics")}


@app.get("/api/v1/stats")
def api_stats():
    return db.stats()

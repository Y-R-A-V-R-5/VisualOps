"""Tables and queries."""
from datetime import datetime, timezone

from sqlalchemy import JSON, ForeignKey, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from app import config


def now():
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class ModelVersion(Base):
    __tablename__ = "model_versions"
    id: Mapped[int] = mapped_column(primary_key=True)
    sha256: Mapped[str] = mapped_column(unique=True)
    version: Mapped[str]
    run: Mapped[str]
    test_map50: Mapped[float]
    test_map50_95: Mapped[float]
    card: Mapped[dict] = mapped_column(JSON)
    registered_at: Mapped[datetime] = mapped_column(default=now)


class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(primary_key=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"))
    filename: Mapped[str]
    image_file: Mapped[str]
    detections: Mapped[list] = mapped_column(JSON)
    count: Mapped[int]
    conf: Mapped[float]
    latency_ms: Mapped[float]
    created_at: Mapped[datetime] = mapped_column(default=now)


config.DATA_DIR.mkdir(parents=True, exist_ok=True)
engine = create_engine(config.DATABASE_URL)


def init_db():
    Base.metadata.create_all(engine)


def session():
    return Session(engine, expire_on_commit=False)


def register_model(card):
    with session() as s:
        row = s.scalar(select(ModelVersion).where(ModelVersion.sha256 == card["sha256"]))
        if not row:
            row = ModelVersion(sha256=card["sha256"], version=card["version"], run=card["run"],
                               test_map50=card["metrics"]["test_mAP50"],
                               test_map50_95=card["metrics"]["test_mAP50_95"], card=card)
            s.add(row)
        else:  # same weights released again: keep the newest report
            row.card, row.version, row.run = card, card["version"], card["run"]
        s.commit()
        return row.id


def add(row):
    with session() as s:
        s.add(row)
        s.commit()
        return row.id


def get_prediction(prediction_id):
    with session() as s:
        return s.get(Prediction, prediction_id)


def history(page):
    query = select(Prediction).order_by(Prediction.id.desc())
    with session() as s:
        rows = s.scalars(query.offset((page - 1) * config.PAGE_SIZE).limit(config.PAGE_SIZE)).all()
        total = s.scalar(select(func.count(Prediction.id)))
    return rows, total


def models():
    with session() as s:
        return s.scalars(select(ModelVersion).order_by(ModelVersion.id.desc())).all()


def stats():
    query = select(func.count(Prediction.id), func.avg(Prediction.latency_ms),
                   func.sum(Prediction.count))
    with session() as s:
        count, latency, objects = s.execute(query).one()
    return {"requests": count, "avg_latency_ms": round(latency or 0, 1), "detections": objects or 0}

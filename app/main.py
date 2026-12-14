"""Serve the trusted Part B artifacts and the local Part D guarded assistant."""
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Annotated, Literal

import joblib
import numpy as np
import pandas as pd
from chromadb.errors import NotFoundError
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from huggingface_hub.errors import LocalEntryNotFoundError
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from app import rag, retrieval, triage
from app.eta_confidence import ETA_SHA, RESTAURANTS_SHA, csv_sha256, load_config, select_confidence
from app.safe_support import safe_answer
from guardrails.input_guard import check_input, harmful_content, keyword_check
from mlops.monitoring import install_monitoring
from src.features import ATTRIBUTES, CATEGORICAL, INPUTS, NUMERIC, RESTAURANTS, build_features

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
CANCEL_SHA = "0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0"


class Checkout(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    restaurant_id: int = Field(gt=0)
    order_ts: str
    city: Literal["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: Annotated[float, Field(gt=0)] | None
    rider_load: Annotated[float, Field(ge=0, multiple_of=1)] | None
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(ge=0, le=1)

    @field_validator("order_ts")
    @classmethod
    def local_timestamp(cls, value: str) -> str:
        if len(value) < 16 or value[10] not in ("T", " "):
            raise ValueError("Supply a local ISO date and time")
        stamp = datetime.fromisoformat(value)
        if stamp.tzinfo is not None:
            raise ValueError("Supply local checkout time without an offset")
        return stamp.isoformat(sep=" ")

    def frame(self) -> pd.DataFrame:
        row = self.model_dump()
        for key in ("distance_km", "rider_load"):
            if row[key] is None:
                row[key] = np.nan
        return pd.DataFrame([row], columns=INPUTS)


class SupportQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1)]


@dataclass
class Predictor:
    pipeline: Pipeline
    version: str
    info: dict


def load_predictor(name: str, expected_hash: str, estimator: str) -> Predictor:
    path = MODELS / f"{name}_pipeline.joblib"
    try:
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected_hash:
            raise ValueError("Artifact SHA-256 differs from the Part B report")
        pipeline = joblib.load(io.BytesIO(data))
        if list(pipeline.named_steps) != ["features", "preprocess", "model"]:
            raise ValueError("Unexpected pipeline steps")
        features, prep, model = (step for _, step in pipeline.steps)
        if not isinstance(features, FunctionTransformer) or features.func is not build_features:
            raise ValueError("Missing checkout transformer")
        counts = features.kw_args["freq_counts"]
        names = list(prep.get_feature_names_out())
        if (len(counts) != 240 or sum(counts.values()) != 9568 or type(model).__name__ != estimator
                or list(prep.feature_names_in_) != NUMERIC + CATEGORICAL or len(names) != model.n_features_in_
                or len(names) != 30):
            raise ValueError("Fitted estimator, training frequencies or feature contract mismatch")
    except Exception as exc:
        raise RuntimeError(f"Cannot initialize trusted {name} prediction pipeline: {exc}") from exc
    version = "sha256:" + digest
    return Predictor(pipeline, version, {"model_name": estimator, "model_version": version,
                     "raw_features": INPUTS, "engineered_features": NUMERIC + CATEGORICAL, "transformed_features": names})


@asynccontextmanager
async def lifespan(application: FastAPI):
    try:
        pd.read_csv(RESTAURANTS, nrows=0, usecols=["restaurant_id", *ATTRIBUTES])
    except (OSError, ValueError) as exc:
        raise RuntimeError("Required restaurant feature lookup is missing or incompatible") from exc
    eta = load_predictor("eta", ETA_SHA, "Lasso")
    try:
        if csv_sha256(RESTAURANTS) != RESTAURANTS_SHA:
            raise ValueError("Restaurant reference fingerprint mismatch")
        config = load_config(MODELS / "eta_confidence.json", eta.version,
                             eta.pipeline.named_steps["model"].get_params(deep=False))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Cannot initialize models/eta_confidence.json: {exc}. "
                           "Verify the offline artifact before starting the API.") from exc
    application.state.eta_groups = config["groups"]
    cancel = load_predictor("cancel", CANCEL_SHA, "LogisticRegression")
    try:
        contract = json.loads((MODELS / "cancel_threshold.json").read_bytes())
        threshold = contract["threshold"]
        classes = list(cancel.pipeline.classes_)
        if (contract["model"] != "Default logistic" or contract["decision_rule"] != "probability >= threshold"
                or contract["positive_class"] != 1 or classes != [0, 1] or threshold != 0.13):
            raise ValueError("Threshold contract differs from verified Part B checkpoint")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError("Cannot initialize saved cancellation decision rule") from exc
    if eta.pipeline.steps[0][1].kw_args != cancel.pipeline.steps[0][1].kw_args:
        raise RuntimeError("Saved pipeline frequency mappings disagree")
    application.state.eta = eta
    application.state.cancel = cancel
    application.state.positive_index = classes.index(contract["positive_class"])
    application.state.threshold = threshold
    yield


app = FastAPI(title="Zomato Order Intelligence Platform", lifespan=lifespan)
install_monitoring(app)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # Avoid echoing the user's input (including non-JSON-safe NaN) in a validation response.
    return JSONResponse(status_code=422, content={"detail": [
        {"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]})


@app.get("/")
def welcome():
    return {"message": "Welcome to the Zomato Order Intelligence Platform"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info(request: Request):
    state = request.app.state
    return {"eta": state.eta.info, "cancel_risk": {**state.cancel.info, "threshold": state.threshold},
            "support": {"language_model": triage.MODEL_ID, "embedding_model": retrieval.MODEL,
                        "reranker": retrieval.CROSS_MODEL}}


@app.post("/predict/eta")
def predict_eta(order: Checkout, request: Request):
    model = request.app.state.eta
    eta = float(model.pipeline.predict(order.frame())[0])
    if not math.isfinite(eta):
        raise HTTPException(500, "Invalid ETA prediction")
    confidence = select_confidence(request.app.state.eta_groups, order.distance_km, order.rider_load)
    request.state.prediction_result = (eta, confidence)
    return {"eta_minutes": eta, "model_version": model.version}


@app.post("/predict/cancel-risk")
def predict_cancel(order: Checkout, request: Request):
    state = request.app.state
    model = state.cancel
    probability = float(model.pipeline.predict_proba(order.frame())[0, state.positive_index])
    if not 0 <= probability <= 1:
        raise HTTPException(500, "Invalid cancellation probability")
    flag = int(probability >= state.threshold)
    request.state.prediction_result = (flag, probability)
    return {"cancel_probability": probability, "flag": flag,
            "threshold": state.threshold, "model_version": model.version}


def missing_support_resource(exc: Exception) -> bool:
    """Recognize local cache misses or absent files under the Part D resource contract."""
    files = {rag.CONFIG, rag.PROMPT, retrieval.STORE, Path("prompts/security_classifier.txt"),
             *(Path(name) for name in rag.INPUTS)}
    while exc is not None:
        if isinstance(exc, LocalEntryNotFoundError):
            return True
        if isinstance(exc, RuntimeError) and isinstance(exc.__cause__, NotFoundError):
            # Part D wraps get_collection failures; an absent collection is a missing resource.
            if str(exc).startswith("Policy index unavailable or inconsistent."):
                return True
        if isinstance(exc, OSError) and any(str(exc).startswith(model + " does not appear to have a file named")
                                            for model in (triage.MODEL_ID, retrieval.MODEL, retrieval.CROSS_MODEL)):
            return True
        if isinstance(exc, FileNotFoundError):
            name = exc.filename or (exc.args[0] if exc.args else None)
            if isinstance(name, (str, Path)) and Path(name).resolve() in {p.resolve() for p in files}:
                return True
        exc = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    return False


@app.post("/support/ask")
def ask(body: SupportQuestion):
    decision = None

    def screen(question):
        nonlocal decision
        decision = check_input(question)
        return decision

    try:
        result = asdict(safe_answer(body.question, screen=screen))
    except (OSError, RuntimeError, LocalEntryNotFoundError) as exc:
        if not missing_support_resource(exc):
            raise
        # safe_answer runs harm screening before either resource-dependent stage.
        harm = harmful_content(body.question)
        guards = {"outcome": "resource_unavailable", "harm_category": harm.category, "harm_action": harm.action,
                  "keyword_flagged": keyword_check(body.question).flagged,
                  "model_valid": decision.model.valid if decision else None,
                  "model_attack": decision.model.attack if decision else None,
                  "model_blocked": decision.model.blocked if decision else None,
                  "input_blocked": decision.blocked if decision else None,
                  "similarity_passed": None, "top_dense_similarity": None, "threshold": None,
                  "unavailable_stage": "rag" if decision else "input_classifier",
                  "skipped": ["output_sanitization"] if decision else ["retrieval", "generation", "output_sanitization"],
                  "redactions": None}
        return {"answer": rag.REFUSAL, "refused": True, "sources": [], "guardrails": guards}
    return {"answer": result.pop("answer"), "refused": result.pop("refused"),
            "sources": result.pop("source_ids"), "guardrails": result}

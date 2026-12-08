from pathlib import Path
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "ml" / "modele" / "spam_classifier.joblib"

app = FastAPI(title="SpamGuard API", version="1.0.0")

if not MODEL_PATH.exists():
    raise RuntimeError(f"Modèle introuvable : {MODEL_PATH}")

model = joblib.load(MODEL_PATH)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Message ou SMS à analyser")


class PredictResponse(BaseModel):
    label: str
    spam_probability: float
    is_spam: bool


@app.get("/")
def root():
    return {"status": "ok", "message": "SpamGuard API is running"}


@app.post("/predict", response_model=PredictResponse)
def predict_spam(payload: PredictRequest):
    try:
        pred = model.predict([payload.text])[0]
        is_spam = bool(pred == 1 or str(pred).upper() == "SPAM")

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba([payload.text])[0]
            spam_prob = float(probs[1]) if len(probs) > 1 else float(max(probs))
        else:
            spam_prob = 1.0 if is_spam else 0.0

        return PredictResponse(
            label="SPAM" if is_spam else "HAM",
            spam_probability=round(spam_prob, 4),
            is_spam=is_spam,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {exc}")